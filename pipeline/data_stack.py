"""CDK stack for the market-data pipeline.

    EventBridge Scheduler (America/New_York)
      ├─ 08:00 daily          → token_keeper   (renew Robinhood session, freshness check)
      ├─ every 5 min, RTH     → collect_quotes (bid/ask snapshots)
      ├─ 16:30 weekdays       → end_of_day     (1-minute bars, merge quotes)
      ├─ 07:00 Tue-Sat        → daily_history  (previous session's daily bars since 2016, earnings)
      ├─ 18:00 weekdays       → macro          (FRED, all vintages)
      ├─ 06:30 Tue-Sat        → dividends      (Yahoo, since 2016)
      ├─ Sat 05:00            → fundamentals   (SEC XBRL facts, append-only)
      ├─ 06:45 Tue-Sat        → insider_trades (SEC Form 4, append-only)
      ├─ 07:15 Tue-Sat        → short_interest (FINRA, twice-monthly figures)
      ├─ 18:15 weekdays       → analyst_ratings (Robinhood, daily snapshot)
      ├─ Mon 07:00            → account_snapshot (positions, cash, margin ratios; overwritten)
      └─ 07:00 daily          → Cost Explorer: keep the `project` cost-allocation tag active
    S3 (Parquet)  ←→  Glue tables (partition projection)  ←  Athena workgroup `pm`
    Failures and budget  →  SNS topic  →  one email address, nothing else

Serverless only: no VPC, NAT gateway, database server or public IP, so the
monthly cost is cents plus whatever you query.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack, TimeZone
from aws_cdk import aws_athena as athena
from aws_cdk import aws_budgets as budgets
from aws_cdk import aws_cloudwatch as cw
from aws_cdk import aws_cloudwatch_actions as cw_actions
from aws_cdk import aws_glue as glue
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_scheduler as scheduler
from aws_cdk import aws_scheduler_targets as targets
from aws_cdk import aws_sns as sns
from aws_cdk import aws_sns_subscriptions as subs
from aws_cdk import aws_ssm as ssm
from constructs import Construct
from pm_pipeline import lake

PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_TAG = ("project", "portfolio-manager")
TOKEN_PARAMETER = "/pm/robinhood/oauth"
FRED_KEY_PARAMETER = "/pm/fred/api_key"
# AWS SDK for pandas publishes its layer ARNs as public SSM parameters.
SDK_PANDAS_LAYER = "/aws/service/aws-sdk-pandas/3.17.1/py3.13/arm64/layer-arn"
PARTITIONS_FROM = "2016-01-01"   # earliest `dt` Athena will consider (room for backfills)
MONTHLY_BUDGET_USD = 10
# Tables copied to the GCP mirror (everything except Athena's scratch results)
MIRRORED_TABLES = ("bars_1m", "quotes", "bars_1d", "earnings", "macro_daily", "universe", "dividends",
                   "fundamentals", "insider_trades", "short_interest", "analyst_ratings")
MIRRORED_FILES = ("history", "account")   # prefixes the mirror copies that are not tables

# Parquet -> Glue/Athena column types; the columns come from the lake's schemas (pm_pipeline.lake)
HIVE_TYPES = {pa.string(): "string", pa.date32(): "date", pa.float64(): "double", pa.int64(): "bigint",
              pa.int32(): "int", pa.bool_(): "boolean", lake.TS: "timestamp"}


def glue_columns(schema: pa.Schema) -> list[tuple[str, str]]:
    return [(f.name, HIVE_TYPES[f.type]) for f in schema]


class DataPipelineStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, alert_email: str,
                 gcp_transfer_subject_id: str | None = None, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ---- Storage ---------------------------------------------------- #
        bucket = s3.Bucket(
            self, "Data",
            bucket_name=f"pm-data-{self.account}-{self.region}",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            # an accidental overwrite stays recoverable for 30 days; a rewrite that changes past
            # rows also keeps the table it replaced, indefinitely, under history/ (pm_pipeline.lake)
            versioned=True,
            lifecycle_rules=[
                s3.LifecycleRule(id="athena-results", prefix="athena-results/",
                                 expiration=Duration.days(7)),
                s3.LifecycleRule(id="old-versions",
                                 noncurrent_version_expiration=Duration.days(30),
                                 abort_incomplete_multipart_upload_after=Duration.days(1)),
            ],
            removal_policy=RemovalPolicy.RETAIN,  # the data outlives the stack
        )

        # ---- Alerts: one topic, one email subscriber -------------------- #
        topic = sns.Topic(self, "Alerts", topic_name="pm-alerts",
                          display_name="Portfolio manager data pipeline", enforce_ssl=True)
        topic.add_subscription(subs.EmailSubscription(alert_email))
        for service in ("cloudwatch.amazonaws.com", "budgets.amazonaws.com"):
            topic.add_to_resource_policy(iam.PolicyStatement(
                principals=[iam.ServicePrincipal(service)],
                actions=["sns:Publish"],
                resources=[topic.topic_arn],
                conditions={"StringEquals": {"aws:SourceAccount": self.account}},
            ))

        # ---- Lambdas ---------------------------------------------------- #
        layer = lambda_.LayerVersion.from_layer_version_arn(
            self, "SdkPandas", ssm.StringParameter.value_for_string_parameter(self, SDK_PANDAS_LAYER))
        code = lambda_.Code.from_asset(str(PIPELINE_DIR), exclude=[
            "cdk.out", "cdk.json", "app.py", "data_stack.py", "README.md", "gcp", "vol_pipeline",
            "**/__pycache__", "*.pyc",
        ])
        def param_arn(name: str) -> str:
            return f"arn:aws:ssm:{self.region}:{self.account}:parameter{name}"

        read_token = iam.PolicyStatement(actions=["ssm:GetParameter"],
                                         resources=[param_arn(TOKEN_PARAMETER)])

        def function(name: str, handler: str, *, memory: int, timeout: Duration, retries: int,
                     max_age: Duration, description: str, single_file: bool = False) -> lambda_.Function:
            """single_file: the job reads a whole table, changes it and writes it back, so two runs at
            once could lose one's rows; it runs one at a time (others wait in the async queue)."""
            log_group = logs.LogGroup(self, f"{name}Logs", log_group_name=f"/aws/lambda/pm-{name}",
                                      retention=logs.RetentionDays.ONE_MONTH,
                                      removal_policy=RemovalPolicy.DESTROY)
            fn = lambda_.Function(
                self, name, function_name=f"pm-{name}", description=description,
                runtime=lambda_.Runtime.PYTHON_3_13, architecture=lambda_.Architecture.ARM_64,
                handler=f"pm_pipeline.handlers.{handler}", code=code, layers=[layer],
                memory_size=memory, timeout=timeout, log_group=log_group,
                retry_attempts=retries, max_event_age=max_age,
                reserved_concurrent_executions=1 if single_file else None,
                environment={
                    "DATA_BUCKET": bucket.bucket_name,
                    "TOKEN_PARAMETER": TOKEN_PARAMETER,
                    "FRED_KEY_PARAMETER": FRED_KEY_PARAMETER,
                    "REFRESH_BELOW_DAYS": "2",
                    "SEC_CONTACT": alert_email,   # SEC wants a contact in the User-Agent
                },
            )
            return fn

        token_keeper = function(
            "token-keeper", "token_keeper", memory=512, timeout=Duration.minutes(2),
            retries=0, max_age=Duration.hours(1),
            description="Renew the Robinhood session when < 2 days remain; check data freshness")
        quotes = function(
            "collect-quotes", "collect_quotes", memory=512, timeout=Duration.seconds(90),
            retries=0, max_age=Duration.minutes(2),
            description="Bid/ask snapshot of the universe every 5 minutes in market hours")
        end_of_day = function(
            "end-of-day", "end_of_day", memory=1024, timeout=Duration.minutes(10),
            retries=2, max_age=Duration.hours(2),
            description="1-minute bars for the day, merge quote snapshots, universe snapshot")
        daily_history = function(
            "daily-history", "daily_history", memory=1024, timeout=Duration.minutes(10),
            retries=1, max_age=Duration.hours(2), single_file=True,
            description="Official daily bars since 2016 (rewritten nightly) and earnings dates")
        dividends = function(
            "dividends", "dividends", memory=512, timeout=Duration.minutes(5),
            retries=1, max_age=Duration.hours(2), single_file=True,
            description="Cash dividends since 2016 from Yahoo Finance (for total returns)")
        macro = function(
            # 1 GB: NFCI/STLFSI4 carry ~400k/250k vintage rows. No whole-job retry:
            # each FRED request is retried inside the job instead.
            "macro", "macro", memory=1024, timeout=Duration.minutes(15),
            retries=0, max_age=Duration.hours(2),
            description="FRED series with all vintages")
        fundamentals = function(
            # ~3M facts for ~150 companies held in memory while the table is rewritten
            "fundamentals", "fundamentals", memory=3008, timeout=Duration.minutes(15),
            retries=1, max_age=Duration.hours(6), single_file=True,
            description="Every XBRL fact in the stocks' SEC filings, append-only by filing")
        insider = function(
            "insider-trades", "insider_trades", memory=1024, timeout=Duration.minutes(10),
            retries=1, max_age=Duration.hours(2), single_file=True,
            description="SEC Form 4 insider transactions filed in the past week, append-only by filing")
        short_interest = function(
            "short-interest", "short_interest", memory=512, timeout=Duration.minutes(5),
            retries=1, max_age=Duration.hours(2), single_file=True,
            description="FINRA short interest since 2017, the last 120 days refetched nightly")
        analyst = function(
            "analyst-ratings", "analyst_ratings", memory=512, timeout=Duration.minutes(2),
            retries=1, max_age=Duration.hours(2),
            description="Today's analyst ratings and price targets (Robinhood), a daily snapshot")
        account = function(
            "account", "account_snapshot", memory=256, timeout=Duration.minutes(2),
            retries=1, max_age=Duration.hours(1),
            description="The account's positions, cash and maintenance ratios (overwrites account/latest.json)")

        bucket.grant_read(token_keeper)
        for fn in (quotes, end_of_day, daily_history, dividends, macro, fundamentals, insider, short_interest,
                   analyst, account):
            bucket.grant_read_write(fn)
        for fn in (token_keeper, quotes, end_of_day, daily_history, analyst, account):
            fn.add_to_role_policy(read_token)
        # Only the token keeper may rotate the session (refresh tokens are single-use).
        token_keeper.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:PutParameter"], resources=[param_arn(TOKEN_PARAMETER)]))
        macro.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter"], resources=[param_arn(FRED_KEY_PARAMETER)]))

        # ---- Schedules (US/Eastern, so DST is handled) ------------------ #
        def cron(**kw) -> scheduler.ScheduleExpression:
            return scheduler.ScheduleExpression.cron(time_zone=TimeZone.AMERICA_NEW_YORK, **kw)

        def invoke(fn: lambda_.Function, max_age: Duration) -> targets.LambdaInvoke:
            return targets.LambdaInvoke(fn, retry_attempts=2, max_event_age=max_age)

        scheduler.Schedule(self, "TokenKeeperSchedule", schedule_name="pm-token-keeper",
                           schedule=cron(minute="0", hour="8"),
                           target=invoke(token_keeper, Duration.hours(1)))
        scheduler.Schedule(self, "QuotesSchedule", schedule_name="pm-collect-quotes",
                           schedule=cron(minute="0/5", hour="9-16", week_day="MON-FRI"),
                           target=invoke(quotes, Duration.minutes(2)))
        scheduler.Schedule(self, "EndOfDaySchedule", schedule_name="pm-end-of-day",
                           schedule=cron(minute="30", hour="16", week_day="MON-FRI"),
                           target=invoke(end_of_day, Duration.hours(2)))
        scheduler.Schedule(self, "DailyHistorySchedule", schedule_name="pm-daily-history",
                           # next morning: a day's daily bar is published after 17:00 ET
                           schedule=cron(minute="0", hour="7", week_day="TUE-SAT"),
                           target=invoke(daily_history, Duration.hours(2)))
        scheduler.Schedule(self, "DividendsSchedule", schedule_name="pm-dividends",
                           # before the 07:00 daily bars and the 12:30 UTC mirror to GCP
                           schedule=cron(minute="30", hour="6", week_day="TUE-SAT"),
                           target=invoke(dividends, Duration.hours(2)))
        scheduler.Schedule(self, "MacroSchedule", schedule_name="pm-macro",
                           schedule=cron(minute="0", hour="18", week_day="MON-FRI"),
                           target=invoke(macro, Duration.hours(2)))
        scheduler.Schedule(self, "FundamentalsSchedule", schedule_name="pm-fundamentals",
                           description="SEC XBRL facts, weekly (filings come quarterly)",
                           schedule=cron(minute="0", hour="5", week_day="SAT"),
                           target=invoke(fundamentals, Duration.hours(6)))
        scheduler.Schedule(self, "InsiderSchedule", schedule_name="pm-insider-trades",
                           description="Form 4 filings of the past week",
                           schedule=cron(minute="45", hour="6", week_day="TUE-SAT"),
                           target=invoke(insider, Duration.hours(2)))
        scheduler.Schedule(self, "ShortInterestSchedule", schedule_name="pm-short-interest",
                           description="FINRA short interest, last 120 days",
                           schedule=cron(minute="15", hour="7", week_day="TUE-SAT"),
                           target=invoke(short_interest, Duration.hours(2)))
        scheduler.Schedule(self, "AnalystSchedule", schedule_name="pm-analyst-ratings",
                           description="Analyst ratings snapshot after the close",
                           schedule=cron(minute="15", hour="18", week_day="MON-FRI"),
                           target=invoke(analyst, Duration.hours(2)))
        # Before the GCP mirror (12:30 UTC, 07:30 ET in winter) and Monday's 09:00 risk check
        scheduler.Schedule(self, "AccountSchedule", schedule_name="pm-account",
                           description="The account for the weekly risk check",
                           schedule=cron(minute="0", hour="7", week_day="MON"),
                           target=invoke(account, Duration.hours(1)))
        # Budgets can only filter on a cost-allocation tag once it is activated, and
        # AWS only lets you activate it after it has seen the tag on billed resources
        # (up to a day after the first deploy). Re-asserting it daily is free.
        scheduler.Schedule(
            self, "CostTagSchedule", schedule_name="pm-cost-tag",
            schedule=cron(minute="0", hour="7"),
            target=targets.Universal(
                service="costexplorer", action="updateCostAllocationTagsStatus",
                input=scheduler.ScheduleTargetInput.from_object({"CostAllocationTagsStatus": [
                    {"TagKey": PROJECT_TAG[0], "Status": "Active"}]}),
                policy_statements=[iam.PolicyStatement(
                    actions=["ce:UpdateCostAllocationTagsStatus"], resources=["*"])],
                retry_attempts=0,
            ))

        # ---- Failure alarms -> email ------------------------------------ #
        for fn, threshold, label in (
            (token_keeper, 1, "token keeper failed (session renewal or data freshness)"),
            (quotes, 3, "quote collector failed 3+ times in an hour"),
            (end_of_day, 1, "end-of-day bars job failed"),
            (daily_history, 1, "daily bars / earnings job failed"),
            (dividends, 1, "dividends job failed (Yahoo refusing requests?)"),
            (macro, 1, "macro (FRED) job failed"),
            (fundamentals, 1, "fundamentals (SEC XBRL) job failed"),
            (insider, 1, "insider trades (SEC Form 4) job failed"),
            (short_interest, 1, "short interest (FINRA) job failed"),
            (analyst, 1, "analyst ratings job failed"),
            (account, 1, "account snapshot failed (Robinhood session, or its instrument data)"),
        ):
            alarm = cw.Alarm(
                self, f"{fn.node.id}Errors", alarm_name=f"{fn.function_name}-errors",
                alarm_description=f"Portfolio manager: {label}. See /aws/lambda/{fn.function_name}.",
                metric=fn.metric_errors(period=Duration.hours(1), statistic="Sum"),
                threshold=threshold, evaluation_periods=1,
                comparison_operator=cw.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
                treat_missing_data=cw.TreatMissingData.NOT_BREACHING,
            )
            alarm.add_alarm_action(cw_actions.SnsAction(topic))

        # ---- Budget on this project's tagged resources only ------------- #
        def notification(kind: str, pct: float) -> budgets.CfnBudget.NotificationWithSubscribersProperty:
            return budgets.CfnBudget.NotificationWithSubscribersProperty(
                notification=budgets.CfnBudget.NotificationProperty(
                    notification_type=kind, comparison_operator="GREATER_THAN",
                    threshold=pct, threshold_type="PERCENTAGE"),
                subscribers=[budgets.CfnBudget.SubscriberProperty(
                    subscription_type="SNS", address=topic.topic_arn)],
            )

        budgets.CfnBudget(
            self, "Budget",
            budget=budgets.CfnBudget.BudgetDataProperty(
                budget_name="portfolio-manager-data",
                budget_type="COST", time_unit="MONTHLY",
                budget_limit=budgets.CfnBudget.SpendProperty(amount=MONTHLY_BUDGET_USD, unit="USD"),
                cost_filters={"TagKeyValue": [f"user:{PROJECT_TAG[0]}${PROJECT_TAG[1]}"]},
            ),
            notifications_with_subscribers=[
                notification("ACTUAL", 50),       # $5 spent
                notification("ACTUAL", 100),      # $10 spent
                notification("FORECASTED", 100),  # on track to exceed $10
            ],
        )

        # ---- Query layer: Glue catalog + Athena ------------------------- #
        database = glue.CfnDatabase(self, "Database", catalog_id=self.account,
                                    database_input=glue.CfnDatabase.DatabaseInputProperty(
                                        name="pm_lake",
                                        description="Portfolio manager market-data lake"))
        loc = f"s3://{bucket.bucket_name}"

        def table(name: str, columns: list[tuple[str, str]], *, partitioned: bool,
                  description: str) -> glue.CfnTable:
            params = {"classification": "parquet", "parquet.compression": "SNAPPY"}
            if partitioned:
                params.update({
                    "projection.enabled": "true",
                    "projection.dt.type": "date",
                    "projection.dt.format": "yyyy-MM-dd",
                    "projection.dt.range": f"{PARTITIONS_FROM},NOW",
                    "projection.dt.interval": "1",
                    "projection.dt.interval.unit": "DAYS",
                    "storage.location.template": f"{loc}/{name}/dt=${{dt}}/",
                })
            t = glue.CfnTable(
                self, f"{name}Table", catalog_id=self.account, database_name="pm_lake",
                table_input=glue.CfnTable.TableInputProperty(
                    name=name, description=description, table_type="EXTERNAL_TABLE",
                    parameters=params,
                    partition_keys=[glue.CfnTable.ColumnProperty(name="dt", type="string")]
                    if partitioned else None,
                    storage_descriptor=glue.CfnTable.StorageDescriptorProperty(
                        location=f"{loc}/{name}/",
                        columns=[glue.CfnTable.ColumnProperty(name=c, type=t_) for c, t_ in columns],
                        input_format="org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat",
                        output_format=(
                            "org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat"),
                        serde_info=glue.CfnTable.SerdeInfoProperty(
                            serialization_library=(
                                "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe")),
                    ),
                ),
            )
            t.node.add_dependency(database)
            return t

        table("bars_1m", glue_columns(lake.BARS_SCHEMA), partitioned=True,
              description="1-minute regular-session bars, raw prices, dt = US/Eastern date")
        table("quotes", glue_columns(lake.QUOTES_SCHEMA), partitioned=True,
              description="Bid/ask/last snapshots every 5 minutes in market hours")
        table("macro_daily", glue_columns(lake.MACRO_SCHEMA), partitioned=False,
              description="FRED observations with every vintage (realtime_start/end)")
        table("bars_1d", glue_columns(lake.DAILY_SCHEMA), partitioned=False,
              description="Official daily bars since 2016, split-adjusted, rewritten nightly")
        table("earnings", glue_columns(lake.EARNINGS_SCHEMA), partitioned=True,
              description="Earnings dates and EPS as known on each snapshot date (dt)")
        table("universe", glue_columns(lake.UNIVERSE_SCHEMA), partitioned=False,
              description="The collection universe (latest snapshot)")
        table("dividends", glue_columns(lake.DIVIDENDS_SCHEMA), partitioned=False,
              description="Cash dividends since 2016 (ex-date, amount on today's share basis)")
        table("fundamentals", glue_columns(lake.FUNDAMENTALS_SCHEMA), partitioned=False,
              description="Every XBRL fact in SEC filings, one row per fact and filing (point-in-time by filed)")
        table("insider_trades", glue_columns(lake.INSIDER_SCHEMA), partitioned=False,
              description="Form 4 non-derivative transactions since 2016 (point-in-time by filing_date)")
        table("short_interest", glue_columns(lake.SHORT_INTEREST_SCHEMA), partitioned=False,
              description="FINRA short interest per settlement date (published about a week later)")
        table("analyst_ratings", glue_columns(lake.ANALYST_SCHEMA), partitioned=True,
              description="Analyst ratings and price targets as shown on each snapshot date (dt)")

        workgroup = athena.CfnWorkGroup(
            self, "Workgroup", name="pm", state="ENABLED", recursive_delete_option=True,
            description="Portfolio manager queries (1 GB scan cap per query)",
            work_group_configuration=athena.CfnWorkGroup.WorkGroupConfigurationProperty(
                enforce_work_group_configuration=True,
                bytes_scanned_cutoff_per_query=1024 ** 3,
                publish_cloud_watch_metrics_enabled=False,
                engine_version=athena.CfnWorkGroup.EngineVersionProperty(
                    selected_engine_version="Athena engine version 3"),
                result_configuration=athena.CfnWorkGroup.ResultConfigurationProperty(
                    output_location=f"{loc}/athena-results/",
                    encryption_configuration=athena.CfnWorkGroup.EncryptionConfigurationProperty(
                        encryption_option="SSE_S3")),
            ),
        )

        # ---- Read-only access for the GCP mirror (pipeline/gcp) ---------- #
        # Google Storage Transfer assumes this role with its Google identity
        # (web identity federation): no AWS keys are stored in GCP, and only
        # that one Google service agent can assume it.
        if gcp_transfer_subject_id:
            transfer_role = iam.Role(
                self, "GcpTransferRole", role_name="pm-gcp-transfer-reader",
                description="Read-only lake access for the GCP mirror (Google Storage Transfer)",
                assumed_by=iam.WebIdentityPrincipal("accounts.google.com", conditions={
                    "StringEquals": {"accounts.google.com:sub": gcp_transfer_subject_id}}),
            )
            transfer_role.add_to_policy(iam.PolicyStatement(
                actions=["s3:ListBucket", "s3:GetBucketLocation"], resources=[bucket.bucket_arn]))
            transfer_role.add_to_policy(iam.PolicyStatement(
                actions=["s3:GetObject"],
                resources=[f"{bucket.bucket_arn}/{t}/*" for t in (*MIRRORED_TABLES, *MIRRORED_FILES)]))
            CfnOutput(self, "GcpTransferRoleArn", value=transfer_role.role_arn)

        for key, value in {
            "BucketName": bucket.bucket_name,
            "GlueDatabase": "pm_lake",
            "AthenaWorkgroup": workgroup.name,
            "AlertsTopicArn": topic.topic_arn,
            "TokenParameter": TOKEN_PARAMETER,
            "FredKeyParameter": FRED_KEY_PARAMETER,
        }.items():
            CfnOutput(self, key, value=value)
