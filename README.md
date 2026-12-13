# Azure Gates
 
A production-like, gate based MLOps pipeline built on Azure ML SDK v2. It checks incoming data for drift, retrains a sleep-disorder risk classifier when drift is found, and only lets a new model reach production if it clears automated quality gates. New models are shadow-tested against the live champion before a manual cutover.
 
**Status:** the pipeline, model lifecycle, tests and CI described below are implemented. Remaining ideas are listed under [Future Improvements](#future-improvements) and [Known Limitations](#known-limitations).
 
## Table of Contents
 
- [Architecture Overview](#architecture-overview)
- [Prerequisites](#prerequisites)
- [Repository Structure](#repository-structure)
- [Pipeline Gates](#pipeline-gates)
- [The Model](#the-model)
- [Model Lifecycle](#model-lifecycle)
- [Predictions and Probability Calibration](#predictions-and-probability-calibration)
- [Testing and CI](#testing-and-ci)
- [Quickstart](#quickstart)
- [Data Asset Governance](#data-asset-governance)
- [Known Limitations](#known-limitations)
- [Future Improvements](#future-improvements)
- [Troubleshooting / Common Issues](#troubleshooting--common-issues)
 
## Architecture Overview
 
````mermaid
flowchart TB
    TF["Terraform (infra/)<br/>Provisions workspace, compute,<br/>storage, IAM roles"]
    ORCH["orchestrator.py<br/>Azure ML SDK v2 DSL<br/>pipeline submission"]
 
    TF -- "provisions" --> ORCH
 
    subgraph WS["Azure ML Workspace"]
        direction TB
 
        DVG["Data Version Gate"]
        DG["Drift Gate"]
        MFG["Model Fit Gate<br/>(trains only if drift detected)"]
        APG["Analysis & Promotion Gate"]
        DEP["Deployment Gate"]
        EP["Managed Online Endpoint<br/>champion + shadow challenger"]
 
        DVG -- "Asset Version" --> DG
        DG -- "Drift Result" --> MFG
        MFG -- "Run ID" --> APG
        APG -- "decision.json" --> DEP
        DEP --> EP
 
        BLOB[("Azure Blob Storage<br/>URI Files / URI Folders<br/>versioned data assets")]
        MLF[("MLflow Tracking<br/>runs, metrics, model registry")]
        COMPUTE["Compute Clusters (CPU / GPU)<br/>custom Docker execution environment"]
 
        DVG -.-> BLOB
        DG -.-> BLOB
        MFG -.-> BLOB
        MFG -.-> MLF
        APG -.-> MLF
        DEP -.-> MLF
        COMPUTE -.-> DVG
        COMPUTE -.-> DG
        COMPUTE -.-> MFG
    end
 
    ORCH -- "submits job" --> WS
````
 
**Key Azure services in play:**
 
| Service | Role in this project |
|---|---|
| **Azure ML Workspace** | Central hub coordinating compute, storage, jobs, and tracking |
| **Azure Blob Storage** | Backs the `URI File` / `URI Folder` data assets passed between gates |
| **Azure ML Compute (CPU/GPU clusters)** | Executes each gate as a job, using a custom Docker-based environment |
| **MLflow (Azure ML-native)** | Tracks experiment runs, metrics, and the model registry |
| **Azure ML Managed Online Endpoints** | Hosts the champion, plus a shadow deployment of the challenger that receives mirrored traffic |
| **Terraform** | Provisions the workspace, compute targets, storage, and IAM roles |
 
## Prerequisites
 
Before running through the quickstart, you'll need:
 
- An Azure subscription with permission to create resource groups, storage accounts, and Azure ML workspaces
- [Terraform](https://developer.hashicorp.com/terraform/install) installed locally
- The [Azure CLI](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli) (`az`), authenticated (`az login`) with access to the target subscription
- Python (version pinned in `.python-version`) and [`uv`](https://docs.astral.sh/uv/getting-started/installation/) installed
- `just` installed if you want to use the provided task runner ([installation guide](https://github.com/casey/just#installation))
- If you plan to use GPU compute: GPU quota approved at the **workspace** level (see Troubleshooting below — this is not the same as subscription-level quota)
- IAM roles `Storage Blob Data Contributor` and `AzureML Data Scientist` assigned to your compute target (Terraform handles this once quota is available)
- Azure App Registration to allow job submission via Github Actions. This is **required** to submit the jobs as the `az` cli tool requires this for authentication before submission (see Quickstart for how to create the required app registration to access your credentials)
 
## Pipeline Gates
 
### 1. Data Version Gate
Cleans the raw data (drops the ID column, strips and imputes values, removes mostly-empty columns), makes a stratified 70/15/15 train/validation/test split, and computes baseline statistics for the numeric features. The splits and baseline are written out as a versioned data asset (`URI Folder`) in the Azure ML workspace, so every downstream run has a traceable, immutable snapshot of what it used instead of a mutable blob path.
 
### 2. Drift Gate
Compares the training split against the baseline statistics for each numeric feature. A feature counts as drifted when its Population Stability Index (PSI) exceeds the threshold in `src/configs/drift_config.yaml` (`0.25`); a two-sample KS test is also computed and logged for context but does not drive the decision. It logs `max_psi`, the number of drifted columns and the full per-feature results to MLflow, and writes `stable` or `drifted`. In this pipeline drift is the **retraining trigger**: the Model Fit Gate only trains when the result is `drifted`.
 
### 3. Model Fit Gate
Runs an Optuna search, trains a final model with the best parameters and logs it to MLflow. See [The Model](#the-model). Emits a Run ID for the promotion gate.
 
### 4. Analysis & Promotion Gate
Registers the new model as a `candidate` (only if its best validation macro F1 clears a `0.70` baseline), then evaluates it against the current champion on the **held-out test set** and writes a `decision.json`. The decision is made by `decide_promotion` in `src/gates/promotion_logic.py`, a pure function with no Azure or MLflow dependencies so it is easy to test:
 
| Order | Check | Outcome if it fails |
|---|---|---|
| 1 | Average latency per row ≤ 15 ms (measured over the test set) | `reject` |
| 2 | Severe-class recall ≥ `MIN_SEVERE_RECALL` (default `0.0`, i.e. disabled until you set it) | `reject` |
| 3 | No champion exists yet | `promote_first` |
| 4 | Severe recall has not dropped more than `0.02` below the champion's | `reject` |
| 5 | Macro F1 is strictly higher than the champion's | `shadow` if yes, `reject` if not |
 
Severe recall is a guardrail because missing a Severe case is the costly error in a risk screen. The floor catches a weak first model and slow erosion across successive promotions; the regression check stops a model with a better macro F1 from quietly getting worse at Severe cases.
 
### 5. Deployment Gate
Acts on the decision, and first makes sure the registered champion is actually live on the endpoint:
 
- `promote_first`: deploys the candidate as the `champion` deployment at 100% traffic.
- `shadow`: deploys the candidate as the `challenger` deployment, which receives a mirrored copy of 10% of traffic (responses are not returned to callers), and retires any older challenger.
- `reject`: archives the candidate.
 
### 6. Promote Challenger (manual)
After the shadow deployment has looked healthy, cut over with:
 
````
just promote
````
 
This needs the same `.env` and `az login` as a pipeline submission. It is equivalent to `PYTHONPATH=src uv run python -m gates.promote_challenger_gate`.
 
This updates the champion deployment to the challenger's model, switches mirroring off, deletes the challenger deployment and flips the registry roles. It is deliberately manual so that someone looks at the shadow results first.
 
## The Model
 
The target is `sleep_disorder_risk` (Healthy, Mild, Moderate, Severe) from a Kaggle sleep health dataset of about 100,000 rows. The classes are imbalanced (roughly 54% / 33% / 8% / 4%).
 
- **Architecture:** a small MLP (`SleepClassifier`): an input block (Linear, BatchNorm, GELU, Dropout), one residual block, and a linear output layer.
- **Training:** Adam with cosine annealing. Loss is cross-entropy with inverse-frequency class weights (computed from the training split only) and label smoothing of 0.1.
- **Selection:** early stopping and checkpoint selection on validation **macro F1**, not loss. The search space (hidden size, batch size, dropout, learning rate, weight decay) lives in `src/configs/training_config.yaml`.
- **Final run:** retrained with the best parameters and the same class weights as the search, then packaged as an MLflow PyFunc model with the scaler, label encoder, model card and calibration artifact.
- **Validation set kept separate:** it is used for early stopping, checkpoint selection and calibration, so the final model is not refit on train plus validation. At this data size the extra data would add little.
 
## Model Lifecycle
 
Every registered model version holds exactly one role, stored as a `deployment_role` tag together with its registry stage. Roles are only ever set through `assign_role` in `src/utils/mlflow_utils.py`, which also makes sure only one version holds `champion` or `challenger` at a time.
 
| Role | Stage | Meaning |
|---|---|---|
| `candidate` | Staging | Registered and being evaluated by the promotion gate |
| `challenger` | Staging | Passed the gate and running as a shadow deployment |
| `champion` | Production | Serving live traffic |
| `archived_challenger` | Archived | Rejected, or replaced by a newer challenger |
| `archived_champion` | Archived | Replaced by a promoted challenger |
 
````mermaid
stateDiagram-v2
    [*] --> candidate : registered
    candidate --> champion : first deployment
    candidate --> challenger : beats champion
    candidate --> archived_challenger : rejected
    challenger --> champion : promoted
    challenger --> archived_challenger : replaced
    champion --> archived_champion : replaced
````
 
A role is recorded only after the matching deployment succeeds, so the registry never claims a champion that is not live.
 
## Predictions and Probability Calibration
 
`predict` returns labels from the argmax of the **raw logits**, so the class weights keep their recall-favouring effect on the decision rule.
 
`predict_proba` returns calibrated class probabilities. Class-weighted training skews probabilities toward rare classes, so two corrections are fitted on the validation set at the end of training and saved as `calibration.json`:
 
1. **Prior correction:** subtract `log(class weight)` from each logit to undo the skew.
2. **Temperature scaling:** divide by one fitted scalar so confidence matches accuracy.
 
Before and after NLL and expected calibration error are logged to MLflow as `calibration_*` metrics.
 
Because labels and probabilities use different rules, the most probable class can occasionally differ from the returned label on borderline cases. That is intentional. `predict_proba` is available when the model is loaded in Python (`mlflow.pyfunc.load_model(...).unwrap_python_model().predict_proba(df)`); the managed endpoint only exposes `predict`.
 
## Testing and CI
 
Run them with:
 
````
uv run pytest        # or: just test
````
 
`pytest` is configured in `pyproject.toml` with `pythonpath = ["src"]`, so the tests import modules the same way the Azure jobs do (`from gates.promotion_logic import ...`). Azure clients are replaced with mocks and the MLflow registry with an in-memory fake, so the tests need no cloud access.
 
GitHub Actions runs two checks on every push and pull request: `lint.yml` (ruff and `uv lock --check`) and `tests.yml` (`pytest`). The pipeline itself is submitted manually via `pipeline.yml` (`workflow_dispatch`).
 
## Quickstart
 
### 1. Provision Azure ML Resources
 
Provision the needed Azure ML resources via terraform
 
````
terraform plan
terraform apply -auto-approve
````
 
Ensure to create a `terraform.tfvars` file to list the secrets for the project
 
### 2. Configure Workspace
 
Create / Rename fields in the `settings/orchestrator_config.yaml` file for your project. This is used only for Azure ML DSL pipeline submission.
Any of this information is injected directly into the Azure ML job runtime and can be fetched via
environment variables
 
````
mv .env.example .env
# Fill in your subscription id, resource group, and workspace name
````
 
### 3. Create Azure ML Execution Environment
 
To configure the local development environ, in a new `uv` project, run
 
````
uv sync --frozen
````
 
This will install the required versions of all packages locally.
 
We need an execution environment on Azure ML to execute our jobs. Azure ML has numerous pre-defined images with packages already installed, but
in my case, I needed some extras added. Our build environment is created based on a defined Docker image, as it allows use to install and us `uv` to build the environment image,
speeding up the install process
 
````
uv run infra/environment/create_environment.py
````
 
This can take quite some time to run, so allow ample time to complete. Once this is done, add the environment name and version to your `settings/orchestrator_config.yaml` file. Make sure the name matches exactly. The name
and version can be found under the `Environment` tab in your Azure ML workspace.
 
### 4. Submit an Azure ML DSL Pipeline Job
 
I've included a just file to make running the commands easier than having to set and source the environment
variables every time.
 
````
just run
````
 
Alternatively, if you want to set the environment variables yourself before the run, you can do the following
 
````
set -a
source .env
set +a
uv run orchestrator.py --allow-dirty
````
 
This configures an Azure ML DSL pipeline build to execute the gates. It makes use of the azure SDK v2 to configure this. Alternatively, you can create the yaml configuration for this and submit jobs using that instead
 
### 5. Run the Tests
 
````
uv run pytest
````
 
No Azure access is needed for the tests.
 
### 6. Github Actions Requirements
In order to submit jobs via Github Actions, we need to create an `AZURE_CLIENT_ID` and `AZURE_TENANT_ID` via Azure App Registrations. This is required to authenticate the `az` cli within the CI/CD workflow. To create these credentials, do the following:
````bash
# 1. Create the app registration
az ad app create --display-name "github-actions-mlops"
# "appId" in the output is the AZURE_CLIENT_ID
 
# 2. Create a service principal for the app (required for role assignment)
az ad sp create --id <appId-from-above>
 
# 3. Get your tenant and subscription IDs
az account show --query "{subscriptionId:id, tenantId:tenantId}" -o table
 
# 4. Assign Contributor role on the resource group
az role assignment create \
  --assignee <appId> \
  --role "Contributor" \
  --scope /subscriptions/<subscription-id>/resourceGroups/<resource-group-name>
# your subscription and resource group in your .env file
 
# 5. Add the federated credential
az ad app federated-credential create \
  --id <appId-from-above> \
  --parameters '{
    "name": "github-actions-production",
    "issuer": "https://token.actions.githubusercontent.com",
    "subject": "repo:<your-github-repo-url>:environment:production",
    "audiences": ["api://AzureADTokenExchange"]
  }'
````
 
Once this is done, register your `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP` and `AZURE_WORSPACE_NAME` as secrets in Github Actions. Then, your CI/CD pipeline should be set up!
 
## Data Asset Governance
 
For this project, we make use of a static csv file as our "raw" data. In reality, this data might come from an S3 bucket of Blob Storage, SQL tables, etc.
This raw data is stored in a `URI File` data asset. This is something that lives in your blob storage
associated with your Azure ML project workspace. With Azure and it's DSL pipelines, we can pass these
data assets to jobs as an `Input`. In this case, Azure automatically injects the asset into the job
runtime, and we can fetch the path to access these jobs (see `orchestrator.py` for how to pass `Input`'s,
and any of the gates for how to access the data).
 
For best practices and ensuring clear data versions between runs, we can register a data asset containing
our data after performing a train-test split. In a DSL pipeline, we define an `Output` that allows us
to create and register data assets from job runs simply by specifying the `name` field (again, see `orchestrator.py` for an example of how to use `Output`'s, and any gate script on how to send an `Output`). With DSL pipelines, we are able to directly any `Output` from a previous gate as an `Input` to another gate. This
is quite powerful and allows us to pass and share information between pipeline jobs easily and cleanly.
 
For this project, we mainly use `URI Files` and `URI Folders` for data assets, but other asset types exist
like model assets, compute assets, etc. The list of assets and their types can be found [in the official documentation](https://learn.microsoft.com/en-us/azure/machine-learning/concept-azure-machine-learning-v2?view=azureml-api-2&tabs=sdk#data)
 
## Known Limitations
 
- **Synthetic-looking data.** The Kaggle dataset is clean and large, so this project is about the pipeline around the model rather than the model's accuracy.
- **Approximate drift baseline.** The baseline is rebuilt as a normal distribution from the stored mean and standard deviation, and only numeric features are checked. Non-Gaussian features can show PSI against that approximation.
- **"Stable" runs are not handled end to end.** When the drift gate reports `stable`, the Model Fit Gate skips training and writes no Run ID, so the promotion gate raises when it looks for one. That path needs an explicit "nothing to do" outcome.
- **`promote_challenger` has only been tested against mocks,** not a live endpoint.
- **Roles are tags plus registry stages.** MLflow model aliases would be a cleaner single source of truth, but I have not confirmed that Azure ML's registry supports them.
 
## Future Improvements
 
This project is not going to be perfect. These are some things off the top of my head that I would like to add once I have completed the original vision
and would like to come back to the project.
 
- [ ] Handle "stable" (no training) runs end to end
- [ ] Use config files for deployment pipelines
- [ ] Additional gate checks for things like schema validation, null validation, etc
- [ ] Feature store integration
 
Everything else is a nice to have, but to me this takes things a step further to a production like setup
 
 
## Personal Note
 
This project has been what feels like a long time coming, but really it's just been a few months of me working on it when I had the time to. In this time, I've had
some ideas for new projects come up that I would eventually like to explore. Once I have completed the original vision for this project, I plan to pause development
for a little while to explore a new project that interests me. After some time, I plan to come back and gradually improve what exists based on the future improvements.
Ideally, I'd like to have my main projects that I come back to and just toy around with, while working on smaller scale POC's, and I think this fits the bill for
one of those big projects.
 
I'm quite proud of what I've learned through Azure over this time, and all of the pain and suffering dealing with GPU access issues, IAM permission role issues, I've
learned a hell of a lot about the Azure ecosystem, and improved my understanding of it as well. That is *exactly* what I was hoping to get out of this, and by the end,
I will have a fully functioning AzureML DSL pipeline. While not production
grade in my eyes (as all things can be improve), it's better than other pipelines I've made.
 
 
## Nice to haves:
- [ ] Add in drift checks for categorical data (don't know how I missed that)
- [ ] Add job for terraform infra CI
- [ ] Make the `@latest` field work for data assets
 
## Troubleshooting / Common Issues
 
In the early stages of development, so far I have experience some issues that caused me a decent amount of pain.
 
- **Issues Creating Data Assets**: This caused me a great headache early on. It simply boils down to not having the `Storage Blob Data Contributor` IAM role attached to your compute target. This is easier to apply with terraform, so if you run into the issue, the solution for me was to run `terraform destroy` and re-apply the plan to get what I needed
- **Issues Submitting Jobs**: This is something else that caused me a lot of pain. Like the data asset issue, you need the `AzureML Data Scientist` IAM role attached to your compute target as well. This is what is running the jobs and needs additional access to the workspace. This one took an embarrassing amount of time to figure out.
- **Azure ML Job Submission Taking Too Long**: This can happen when you try to submit an Azure ML job and it tries to upload your entire codebase as part of the job execution. You can simply get around this by creating an `.amlignore` file and only uploading exactly what is needed. Once this was fixed, this has not been an issue since
- **GPU Access in Azure ML**: I initially did another AzureML project several months back, and I was looking to get GPU access for that project as well. I only very recently identified (As embarrassing to say), that I need to request the GPU access from *inside* the AzureML *WORKSPACE*, rather than at the *SUBSCRIPTION* level. The pain of back and forth with support requests, and thinking that GPU's are impossible to get, was simply performed by requesting access inside my workspace. To do the same, first head to **Azure Machine Learning** > **Quota** > . From there, you can configure your workspace quota and request GPU access.
- **Using Terraform to Create Resources**: At first, it is easier to use terraform to ignore compute, and instead spin up other resources, and see what compute is available to you. In my case, for both CPU and GPU clusters, I
needed to request access first from Azure, receive approval, and then spin up the compute targets using terraform. This way, you won't run into issues with access certain computes that are not yet available to you.
Once you have the quota available, adding your compute and required IAM roles to your compute can be taken care of by Terraform itself
- **Azure ML Conflicting MlFlow versions**: This is perhaps one of the bigger pain points that I had experienced. When installing azureml-mlflow, it installs `mlflow-skinny` alongside it. The skinny package is missing some
of the essential pieces, so we need to install the standard `mlflow` package alongside this. There is really no issue when logging experiments to your workspace MlFlow instance, but the greatest issue is when you try and log
a model. If you install the latest MlFlow version, you might run into `api/v2/... not available` or something similar to that. This took some time to figure out, but Azure ML still uses older versions of MlFlow within it's
ecosystem. Since you are using a new version, trying to log a model will and use the *NEW* API, rather than the old one. Additionally, you need both `mlflow` and `mlflow-skinny` to be pinned to the same version, otherwise
the issue will still persist. After much trial and error, I found that forcing both `mlflow` and `mlflow-skinny` to version 2.7.1 made logging models work. I'm not sure if this is a known problem with Azure ML, or perhaps
I have done something incorrectly when configuring my workspace, but this took literal **DAYS** to figure out. Save yourself the time and energy, and make sure you pin both of these versions before logging any of the models
 
 
