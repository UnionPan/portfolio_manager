# The images the Cloud Run jobs and services run (Terraform loads this file on every plan and apply).
# `just ml-release` builds a new vol-pipeline image and updates its tag here.

vol_pipeline_image_tag = "bf1ac7e"   # the short git commit the image was built from
mlflow_image_tag       = "3.16.1-r2" # <MLflow version>-r<image revision>
