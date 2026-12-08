# Verification record

Verification performed locally on Windows with Python 3.12.14. Exact Python packages are recorded in `requirements-lock.txt` and core model versions in `results/metrics.json`. Node dependencies are locked in `dashboard/package-lock.json`.

| Check | Result |
|---|---|
| Full Python training pipeline | Passed; data, models, metrics, predictions and figures generated |
| Python test suite | 9 passed |
| Streamlit | AppTest passed for all three models, zone/status filters, positive/negative prediction and range warnings; fitting forbidden during app tests |
| Streamlit browser | Four-tab dashboard rendered; explorer chart, counts and controls verified at 1280px |
| Cleaning behavior | Tested exact duplicate removal and idempotence; invalid labels and infinities rejected |
| Evaluation separation | Tested no row or simulated location-code overlap |
| Saved model | Fresh predictions match saved exported scores |
| API | Summary, filter combinations, empty result, CSV, input validation, range warnings and inference passed |
| Dashboard unit test | 1 passed |
| React production build | Passed; Vite generated production assets |
| Notebook | Every cell executed locally in a Jupyter kernel without errors |
| Notebook/local consistency | Test metric objects match exactly |
| Live browser | Dashboard loaded through FastAPI; zone and alert filters returned expected counts; normal and possible-leak inference verified |
| Responsive review | Mobile 390px, desktop 1280px and default panel reviewed; temporary viewport reset |
| Report PDF | Generated from the same authored prose and results; pages rendered for visual review |
| Word rendering | Packaged renderer attempted; bundled LibreOffice executable unavailable |
| Hosted Colab | Not executed on Google's hosted runtime; self-contained notebook and instructions supplied |
| Docker build | Passed on Docker Desktop's Linux engine; trained models and built React assets included |
| Container HTTP smoke test | Passed: dashboard HTML/assets, readiness, summary, filters, CSV export and live inference |
| Windows/Linux consistency | Test confusion matrix and F1 reproduced in the container |
| Public hosting | Not deployed |

Windows sandbox restrictions blocked the socket used by the API testing code and local Jupyter kernel. Both tests were rerun with approved unsandboxed execution. This was an environment restriction rather than a model/API defect. Notebook testing found a missing-parent import error in the local download branch; it was corrected and the complete notebook rerun successfully.

The report PDF is the inspected reference layout. The editable DOCX is a review copy and needs a pagination check in Word before submission. No claim is made that it was visually inspected in native Word. The presentation is rendered and package-validated; native PowerPoint editing was not exercised. Test-library output included a Starlette deprecation warning; requests passed. Vite reported a bundle-size advisory for the chart library, not a failed build.

No tests establish real-world leak accuracy or actual ROI. Those require independent field evidence.

Container details are recorded in `DOCKER_SMOKE.json`. The temporary test container listened only on localhost port 8001 and was stopped after testing. The image remains available locally as `smart-water-project:streamlit`. The Docker CLI required unsandboxed access to the local Docker engine.

GitHub CI initially collected the standalone notebook runner as a pytest module and lacked its locally registered kernel. Test discovery now targets `tests/`; the notebook runner creates a temporary kernel specification using the current interpreter and executes as an explicit separate CI step.

The Linux CI suite passed all nine tests. Notebook metric comparison allows 1e-12 floating-point tolerance across platforms, while confusion matrices, row counts and thresholds remain exact. Differences beyond this tolerance print the metric name and values and fail the check.
