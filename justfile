# One place to run, check and deploy everything: `just` lists the recipes.
#
#   just up          the dashboard and the MLflow proxy
#   just status      health of both clouds and the lake (read-only)
#   just plan        preview every cloud change (read-only)
#   just deploy      checks, then AWS, then GCP; each shows its changes and asks first
#   just ml-release  build the training image from the committed code and roll it out
#
# AWS runs the data collectors (pipeline/, CDK); GCP runs the lake mirror, MLflow and training
# (pipeline/gcp/, Terraform). Install with `brew install just`.

set shell := ["zsh", "-cu"]

project := "portfolio-manager-lake"
gcp := "--project=" + project + " --region=us-central1"

# gcloud needs a Python it supports; Homebrew's 3.13 is the one that works on this Mac
export CLOUDSDK_PYTHON := env("CLOUDSDK_PYTHON", if path_exists("/opt/homebrew/bin/python3.13") == "true" { "/opt/homebrew/bin/python3.13" } else { "" })
# the BigQuery client's default DNS resolver fails from the laptop
export GRPC_DNS_RESOLVER := "native"
# MLflow signs in with its own copy of your Google login (just mlflow-login, once), kept apart from
# gcloud's usual one: Cloud Run accepts only a login issued to gcloud itself, and other Google tools
# (an editor plugin, say) can swap theirs into the usual one. app/backend/serving.py uses it too.
export PM_MLFLOW_GCLOUD := env("PM_MLFLOW_GCLOUD", home_directory() / ".config" / "gcloud-portfolio-manager")

# list the recipes
default:
    @{{ just_executable() }} --justfile {{ justfile() }} --list --unsorted

# one-time: Python environment, .env, data directories, frontend packages
setup:
    ./setup.sh

# the dashboard (API, Jupyter, Lab, web) and the MLflow proxy; Ctrl-C stops both
[no-exit-message]
up:
    #!/usr/bin/env zsh
    set -u
    holder=$(lsof -nP -t -iTCP:5055 -sTCP:LISTEN 2>/dev/null | head -1)
    if [[ -z $holder ]] && {{ just_executable() }} --justfile {{ justfile() }} _mlflow-signed-in; then
        CLOUDSDK_CONFIG=$PM_MLFLOW_GCLOUD gcloud run services proxy mlflow {{ gcp }} --port=5055 &
        proxy=$!
        trap 'kill $proxy 2>/dev/null' EXIT INT TERM
    elif [[ -z $holder ]]; then
        echo "MLflow proxy: not started, so the MLflow UI and the trained models are unavailable."
    elif [[ $(ps -o comm= -p $holder) == *cloud-run-proxy ]]; then
        echo "MLflow proxy: already running on http://127.0.0.1:5055"
    else
        echo "Port 5055 is held by $(ps -o comm= -p $holder) (pid $holder), so the MLflow proxy can't start."
    fi
    .venv/bin/portfolio-manager start

# only the MLflow UI, at http://127.0.0.1:5055
[no-exit-message]
mlflow: _mlflow-signed-in
    CLOUDSDK_CONFIG=$PM_MLFLOW_GCLOUD gcloud run services proxy mlflow {{ gcp }} --port=5055

# one-time: the Google login MLflow uses, apart from gcloud's usual one (a browser opens: pick your GCP account)
mlflow-login:
    CLOUDSDK_CONFIG=$PM_MLFLOW_GCLOUD gcloud auth login

# lint, tests and the frontend type check
check:
    .venv/bin/ruff check .
    .venv/bin/python -m pytest
    npm --prefix app/frontend run --silent typecheck

# save today's option chains from Robinhood (read-only token), for the Options tab and the research
options-snapshot *symbols="SPY QQQ": _aws-signed-in
    .venv/bin/python -m core.options.chain {{ symbols }}

# rerun the options research (docs/options.md) on the lake and the latest saved SPY and QQQ chains
options-research:
    .venv/bin/python -m core.options.research

# health of both clouds and the lake (read-only)
status:
    #!/usr/bin/env zsh
    set -u
    echo "== AWS collectors"
    if aws sts get-caller-identity >/dev/null 2>&1; then
        total=$(aws cloudwatch describe-alarms --alarm-name-prefix pm- --query 'length(MetricAlarms)' --output text)
        firing=$(aws cloudwatch describe-alarms --alarm-name-prefix pm- --state-value ALARM --query 'MetricAlarms[].AlarmName' --output text)
        if [[ -z $firing ]]; then echo "alarms: all $total OK"; else echo "alarms FIRING: $firing"; fi
    else
        echo "signed out: run aws login"
    fi
    echo "\n== Training (Cloud Run job vol-train), last 3 runs"
    gcloud run jobs executions list --job vol-train {{ gcp }} --limit 3 \
        --format='table(status.completionTime:label=FINISHED,status.succeededCount:label=SUCCEEDED,status.failedCount:label=FAILED)'
    echo "\n== Mirror (S3 to GCS), last 3 runs"
    gcloud transfer operations list --project={{ project }} --limit 3 \
        --format='table(metadata.startTime:label=STARTED,metadata.status:label=STATUS,metadata.counters.objectsCopiedToSink:label=FILES)'
    echo "\n== Lake: last write per table (UTC), from BigQuery"
    week="dt >= cast(date_sub(current_date(), interval 7 day) as string)"
    sql="select 'quotes' as table_name, max(snapshot_ts) as last_write from pm_lake.quotes where $week"
    for t in bars_1d macro_daily dividends fundamentals insider_trades short_interest; do
        sql+=" union all select '$t', max(ingested_at) from pm_lake.$t"
    done
    for t in bars_1m earnings analyst_ratings; do
        sql+=" union all select '$t', max(ingested_at) from pm_lake.$t where $week"
    done
    bq --project_id={{ project }} query --quiet --use_legacy_sql=false --format=pretty "$sql order by 1"

# preview every cloud change (read-only)
plan: _aws-signed-in
    cd pipeline && npx --yes aws-cdk@2 diff
    cd pipeline/gcp && GOOGLE_OAUTH_ACCESS_TOKEN=$(gcloud auth print-access-token) terraform plan

# the checks, then the AWS stack, then the GCP project
deploy: check deploy-aws deploy-gcp

# the AWS collectors (CDK stack PortfolioManagerData): shows the changes, asks, deploys
deploy-aws: _aws-signed-in
    #!/usr/bin/env zsh
    set -euo pipefail
    cd pipeline
    if npx --yes aws-cdk@2 diff --fail; then
        echo "AWS: no changes"
        exit 0
    fi
    if ! read -q "?Deploy these AWS changes? [y/N] "; then
        echo "\nAWS: skipped"
        exit 0
    fi
    echo
    npx --yes aws-cdk@2 deploy --require-approval never

# the GCP project (Terraform in pipeline/gcp): shows the plan and asks before applying
deploy-gcp:
    cd pipeline/gcp && GOOGLE_OAUTH_ACCESS_TOKEN=$(gcloud auth print-access-token) terraform apply

# build the training image from the committed code (Cloud Build), then roll it out with Terraform
ml-release: check
    #!/usr/bin/env zsh
    set -euo pipefail
    if [[ -n $(git status --porcelain -- core pipeline/vol_pipeline) ]]; then
        echo "Commit core/ and pipeline/vol_pipeline/ first: the image is tagged with the commit it is built from."
        exit 1
    fi
    tag=$(git rev-parse --short HEAD)
    gcloud builds submit . --config=pipeline/vol_pipeline/cloudbuild.yaml {{ gcp }} --substitutions=_TAG=$tag
    perl -pi -e "s/^vol_pipeline_image_tag\s*=.*/vol_pipeline_image_tag = \"$tag\"/" pipeline/gcp/images.auto.tfvars
    {{ just_executable() }} --justfile {{ justfile() }} deploy-gcp
    echo "Commit pipeline/gcp/images.auto.tfvars to record the release ($tag)."

[no-exit-message]
_mlflow-signed-in:
    @[[ -n $(CLOUDSDK_CONFIG=$PM_MLFLOW_GCLOUD gcloud auth list --filter=status:ACTIVE --format='value(account)' 2>/dev/null) ]] \
        || { echo "MLflow: no login of its own yet, run just mlflow-login (once)"; exit 1; }

_aws-signed-in:
    @aws sts get-caller-identity >/dev/null 2>&1 || { echo "AWS: signed out, run aws login"; exit 1; }
