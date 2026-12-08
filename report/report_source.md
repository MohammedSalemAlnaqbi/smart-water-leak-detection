# Smart water consumption and leakage detection

## Executive summary

This project develops and evaluates a small leak-classification prototype for a UAE water-management use case. The business purpose is to help a maintenance team identify sensor readings that deserve investigation, potentially shortening the interval between detection and repair. DEWA provides the organizational context, but this work uses no DEWA operational records. The empirical dataset consists of 5,000 synthetic pipeline sensor observations published on Kaggle. It contains 13 columns, including a binary leakage label, and no timestamps. Consequently, the analysis cannot establish seven months of consumption history, predict future failures or measure actual water savings.

Six sensor variables feed a shallow decision tree and an XGBoost classifier. A majority-class model provides a basic comparison. Complete simulated location codes are separated between training, validation and test sets. Threshold selection uses validation data, and the test set remains separate. On 989 test observations, XGBoost identifies 67 of 68 leak-labelled records, misses one and raises one false alert. Precision, recall and F1 are each approximately 98.53%. The shallow tree achieves a slightly higher F1 of 99.27%, demonstrating that additional complexity does not guarantee an improvement on rule-generated labels.

The deliverables include a reproducible Python pipeline, an explanatory Colab notebook and an interactive React dashboard served through a Python API. The recommendation is a controlled field pilot comparing the simple tree with XGBoost, using verified leak events and actual maintenance outcomes. Financial benefits remain scenarios until the pilot measures leak duration, repair effectiveness, water volume and response cost.

## 1 Introduction and background

### 1.1 Business setting

The project addresses water management in UAE residential and commercial buildings through the practical problem of deciding which unusual readings require attention. A water utility or facilities team must distinguish genuine leakage from normal demand variation, equipment operation and sensor faults. An alert becomes useful only when somebody can investigate it, determine the cause and complete an appropriate response. The purpose of the proposed analytics is therefore to support a maintenance decision rather than merely produce a classification score.

DEWA is the proposed organizational context because smart metering already forms part of Dubai's water-management infrastructure. In July 2024, DEWA reported achieving full smart water meter installation in Dubai (Dubai Electricity and Water Authority [DEWA], 2024). That establishes a relevant setting for research into automated analysis. It does not establish access to those meters, permission to integrate this prototype or the existence of an unaddressed gap in DEWA's current systems. This project is an independent educational prototype and makes no claim of utility endorsement.

The 2026 United Nations Water Conference provides a timely policy connection. The United Nations confirms the conference takes place in Abu Dhabi from 8 to 10 December 2026, co-hosted by the UAE and Senegal (United Nations, 2026). The project relates to its broader objective of progressing sustainable water management through practical innovation. Conference relevance is contextual: neither attendance nor conference support forms part of the empirical evidence. The project's contribution must stand on the quality of its data handling and the usefulness of its recommendations.

### 1.2 The business challenge

An undetected leak may continue to waste water until a customer notices an unusual bill, staff observe physical damage or an existing monitoring system flags a problem. Conversely, an unreliable detector may repeatedly request inspections that reveal no fault. A useful solution must balance missed leaks against unnecessary work. The operational question is whether sensor analysis can help direct limited inspection capacity toward readings associated with leakage, while explaining the limitations of that analysis to a manager.

The cost of inaction has several possible components: water lost before repair, energy associated with supply, staff time spent locating the problem and potential damage. This dataset provides no measured repair costs, monetary losses, leak duration or before-and-after consumption. Therefore, it cannot support a numerical estimate of actual cost of inaction in DEWA or UAE buildings. Section 5 provides a transparent illustrative business calculation instead. Treating that calculation as a scenario preserves the distinction between a plausible business mechanism and a demonstrated financial result.

### 1.3 Scope and research question

The submitted proposal focused on abnormal smart-meter consumption, including comparison with historical usage. The client-selected dataset is narrower in some respects and different in others: it describes simulated pipeline telemetry, including pressure, flow, temperature, vibration, pump speed and operational hours. It is not a longitudinal collection of building consumption readings. The implemented question is consequently: how well can a compact classifier distinguish synthetic leak-labelled pipeline readings at simulated locations excluded from model training?

This adjustment preserves the leakage-detection objective while explicitly limiting what can be concluded about consumption reduction. It needs to remain visible in the final presentation and in any faculty discussion of alignment with the approved proposal. The project does not invent timestamps, turn equipment age into calendar dates or claim predictive lead time. A future field study would require actual time-stamped building meter records and verified incident outcomes to address the proposal's full original scope.

### 1.4 Objectives and stakeholders

The first objective is to document the exact source and prepare a reproducible dataset with a complete profile and cleaning log. The second is to compare a simple baseline and tree model with XGBoost using separated training, validation and test observations. The third is to evaluate precision, recall, F1 and false-positive rate, and explain the features associated with predictions. The fourth is to demonstrate how a manager could inspect results through a minimal dashboard and identify the evidence needed for a real pilot.

The principal prospective users are utility analysts, facilities managers and maintenance supervisors. Analysts need a repeatable workflow and clear data definitions. Managers need an understandable queue of possible problems. Maintenance teams need enough context to decide whether to inspect, defer or request better readings. Residents and building operators would benefit only if investigation leads to effective repairs without excessive interruptions. These relationships motivate human review, clear alert labels and a refusal to interpret every unusual reading as confirmed physical leakage.

## 2 Literature and analytical approaches

### 2.1 Evidence selection

The literature review draws on five relevant journal articles published between 2023 and 2026, complemented by official DEWA and United Nations information. The selected articles cover abnormal meter consumption, ensemble learning, operational leak management, household meter interpretation and the relationship between model inputs and dataset design. The review is a focused preliminary synthesis rather than a systematic review performed by this project. Claims about each study remain limited to the publisher material inspected, and published scores are not treated as directly comparable benchmarks.

Ghamkhar et al. (2023) investigate abnormal consumption using low-resolution water meter data, DBSCAN and time-series complexity. Their study establishes an alternative analytical route when the problem concerns unusual patterns and dependable labels are scarce. Its household-consumption setting is closer to the original proposal than the pipeline telemetry used here. For the present project, it helps explain why method selection depends on data structure. Its existence does not make DBSCAN mandatory or justify constructing a time series when the selected CSV contains no timestamps.

Kanyama et al. (2025) examine ensemble approaches to anomaly detection in smart water metering using household consumption data and address class imbalance through resampling methods. The study supports considering multiple models and examining minority-event detection. Its observations, label construction and evaluation conditions differ from this Kaggle dataset. Consequently, the current project borrows the analytical concern about imbalance without adopting the paper's published performance as an expected target or claiming that the same preprocessing choices must work here.

Rajan and Li (2025) review flow-based automated leak management and emphasize the relationship between data acquisition, detection models and alerting. This operational perspective is important because a successful classifier is only one component of a useful service. In the present design, the Python model produces a score, the dashboard helps a person inspect readings and an eventual maintenance workflow would establish whether action is justified. The project demonstrates those first two components but does not claim a fully automated leak-management service.

Wilhelm et al. (2023) investigate recognition of household activity events from smart water meter measurements. Their application differs from leakage detection, but it demonstrates why water readings have behavioral meaning and why the intended outcome must be defined carefully. Here, it cautions against interpreting every change in demand as a defect. It also supports separating the proposed household-meter use case from a synthetic industrial sensor table. The present CSV cannot substantiate conclusions about household occupancy, activity or privacy-preserving activity recognition.

Zuñiga-Uribe et al. (2026) organize leak-detection research by models, sensor inputs, databases and output strategies. Their review highlights the importance of dataset characteristics alongside algorithm choice and identifies extensive use of simulated data in the field. The implication for this work is methodological caution. A synthetic dataset can demonstrate a workflow, but its construction determines which relationships a model can learn. The review does not independently validate the Kaggle generator, its physical realism or the ability of this prototype to transfer to an actual UAE network.

### 2.2 Choice between classification and anomaly detection

Classification learns a relationship between observed inputs and supplied categories. It is appropriate for the implemented task because every source row includes a binary Leakage_Flag. Unsupervised anomaly detection instead identifies observations that differ from a learned pattern of normality. Both approaches could support water research, but they answer different questions. This project uses classification as its primary method and describes the labels as synthetic. It does not treat the presence of labels as proof that a physical leak was independently observed.

A third possible approach is forecasting future consumption or failure. That would require an explicit prediction time and a future outcome, together with a defensible chronological test. The source provides neither. Operational hours describe equipment age and cannot establish when a reading occurred. Accordingly, forecasting, seasonal trends, rolling demand windows and early-warning lead time are outside this implementation. This boundary is a direct consequence of the data contract, not a claim that forecasting lacks value for the broader business problem.

### 2.3 Baselines and model complexity

A majority-class classifier is included because leak labels form only 6.46% of the full source. Predicting every row as normal can therefore achieve apparently strong accuracy without detecting a single labelled leak. This baseline demonstrates the weakness of accuracy as the sole headline measure. A shallow decision tree provides a more useful second comparison. Its small number of conditional splits can approximate simple threshold relationships and offers a transparent alternative when the label-generation process itself is rule based.

XGBoost is the client-requested primary candidate. In this implementation, a modest number of shallow boosted trees learns nonlinear relationships between the six sensor inputs and the target. The configuration limits complexity and uses CPU processing suitable for a local machine or notebook service. XGBoost is retained for demonstration even when the simpler tree performs better. The business recommendation therefore depends on comparative evidence rather than on the requested algorithm's reputation. Adding more complex models would offer limited value before the data limitations are addressed.

### 2.4 Evidence gap and contribution

The main gap addressed by this project is practical reproducibility within the available course timeframe: one documented source, an explicit quality audit, separated model evaluation and a usable prototype. It is not a claim to invent a new leak-detection algorithm or outperform published studies. Its value lies in making the assumptions and decisions traceable. An examiner can follow the raw source through preparation, training and model outputs, and a manager can see how those outputs might inform investigation.

Published household studies, pipeline simulations and utility announcements use different observational units. Comparing their headline accuracy values would obscure those differences. This report instead compares its models on one fixed test set and uses literature to interpret the limits of that experiment. External evidence establishes relevance and alternative approaches. Internal results establish what happened in this implementation. The resulting recommendation is a controlled empirical next step, rather than immediate adoption based on a high synthetic-data score.

## 3 AI methodology and data strategy

### 3.1 Source and observational unit

The source is Talha97s' Smart Water Leak Detection Dataset on Kaggle. The downloaded archive includes two CSV files with 5,000 rows and 13 columns each. Inspection shows the versions contain the same observations with different headings; one adds explicit units. Only the unit-labelled version feeds the model. Appending the files would double-count the observations and create an unjustified apparent increase in sample size. The original files are retained, and a SHA-256 checksum identifies the exact selected input in the saved audit.

The publisher's description explicitly identifies synthetic sensor generation and rule-based thresholds for labels. Although its subtitle uses the phrase real-world, the description provides the more specific provenance statement. No source generator or independent physical validation was supplied in the material inspected. Kaggle metadata lists an MIT licence, which is recorded alongside attribution. The public nature of the source permits a practical educational demonstration without disclosing actual utility customers. It does not establish ownership of or access to confidential DEWA data.

Each row represents a simulated sensor observation. The schema contains six sensor measurements, six geographic or identifying fields and one target. Location codes repeat, so the rows cannot be interpreted as 5,000 unique pipelines. The location-code combinations total 125. No column records date, time, sampling interval, building type, household usage, confirmed repair or cost. These absences prevent credible estimates of temporal persistence, building-specific consumption, leak duration and actual monetary savings.

### 3.2 Profiling and cleaning decisions

Profiling checks column types, non-missing counts, distinct values, numeric ranges and target distribution. The selected input contains zero missing cells and zero exact duplicate rows. Both target values occur, with 323 positive labels and 4,677 negative labels. These results answer the client's immediate cleaning question: the file still requires a quality audit and preparation, but this version does not require invented missing-value filling or duplicate deletion. The cleaning log records checks with zero affected records as valid outcomes.

The preparation function validates the required schema, numeric conversion, binary non-missing labels, finite readings, nonnegative sensor values and permissible geographic coordinate bounds. Unexpected invalid values produce an explicit error requiring source review. This avoids silently converting unknown strings into apparently legitimate sensor measurements. Exact duplicate rows, if introduced into a future copy, are removed and counted. Repeating a valid location code is not itself a duplicate because different sensor observations may share a simulated location.

Interquartile-range checks identify statistical extremes for each sensor feature. These observations are retained. A leak detector may rely on precisely the rare pressure or vibration patterns that a generic cleaning routine would delete. An extreme is therefore a prompt to investigate, not automatic proof of a data error. The source lacks independent engineering annotations needed to classify all extremes physically. The project makes this uncertainty visible instead of removing difficult observations to improve a score.

### 3.3 Feature definitions and exclusions

The six prediction inputs are Pressure_PSI, Flow_Rate_Lmin, Temperature_C, Vibration_mms, RPM and Operational_Hours_h. Units remain attached to headings throughout the Python code, API and dashboard. Pressure and flow describe hydraulic conditions in the simulation. Temperature, vibration and pump speed provide operational context. Operational hours describe accumulated equipment use. Their business rationale is to represent available telemetry, while their actual contribution is assessed empirically through validation-set feature permutation rather than presumed from their names.

Zone, Block, Pipe, Location_Code, Latitude and Longitude are excluded from prediction. They remain available for grouping, interpretation and dashboard filtering. This choice reduces the opportunity to memorize arbitrary simulated geography and makes the input requirements of the inference form simple. Leakage_Flag is strictly the target and never enters the feature matrix. No additional time features are created because no timestamps exist. The model consequently uses six raw sensor features, not twelve inputs and not thirteen features.

### 3.4 Split design and leakage controls

The split uses GroupShuffleSplit to separate complete Location_Code groups. Approximately 20% of groups form the test set. A second split assigns approximately 25% of the remaining groups to validation, leaving roughly 60% for training overall. Exact row counts differ from those percentages because groups vary in size. The saved audit records each split's row count, positive-label count and number of simulated locations. Automated tests confirm that row indices and location codes never overlap between splits.

Median imputation is part of each fitted model pipeline and learns only from training observations. The selected source has no missing sensor values, so the imputer does not alter its observed readings, but the design protects against leakage when future examples contain gaps. No scaling is required for the tree models. Validation data select the operating threshold; test observations do not determine preprocessing settings, threshold choice or model configuration. These controls reduce evaluation contamination without claiming independence of the underlying synthetic generator.

### 3.5 Quality assessment and reproducibility

The quality audit considers completeness, uniqueness, validity, consistency, timeliness and accuracy. Completeness is strong at the cell level because the supplied file has no blanks, but it is incomplete for the original research question because dates and actual building identifiers are absent. Uniqueness is assessed at the observation level rather than by requiring every location code to appear once. Validity checks confirm schema and basic numerical constraints. Consistency includes using one version of the source with explicit units and keeping the target separate from prediction inputs.

Timeliness cannot be established from a publication date. A dataset update describes when a publisher released a file, while an observation period describes when measurements occurred. These are different concepts. Accuracy is likewise uncertain: synthetically plausible readings are not verified physical measurements. The appropriate audit rating for source-to-reality accuracy is therefore unresolved rather than green. This distinction prevents the absence of missing cells from being mistaken for evidence that the data fully represent the intended application.

The project uses one-page source and feature documentation to keep these judgments usable. The source record identifies the publisher, URL, licence statement, downloaded version, checksum and synthetic provenance. The feature record explains every input's unit and role, along with excluded fields. The cleaning log records each check, affected count and decision. Together, they explain why preparation was necessary even when no rows needed correction. They also allow a reviewer to challenge a specific assumption without searching through the whole notebook.

Reproducibility has several layers. The raw source remains unchanged, model randomness uses fixed seeds and the saved outputs identify package versions. A standalone notebook includes the same Python pipeline logic as the local project. The API loads the trained model and preserves the feature order expected during fitting. Automated tests compare saved prediction scores with fresh inference, check group separation and exercise invalid-input handling. These checks establish implementation consistency; they cannot validate the physical truth of synthetic labels or the business assumptions behind an eventual deployment.

### 3.6 Model configuration and validation

The simple tree uses maximum depth three with a fixed random seed. XGBoost uses 150 trees, depth three, learning rate 0.08, subsample 0.9, histogram tree construction and two CPU threads. This deliberately small configuration keeps execution accessible. The project compares nine candidate XGBoost score thresholds from 0.1 to 0.9 on validation data. It selects the threshold with highest validation F1, resolving ties by recall and then proximity to 0.5. The selected threshold is 0.5.

Three-fold grouped cross-validation on development data provides a secondary stability check without exposing test observations to tuning. Feature permutation uses validation data and reports the decrease in F1 when one sensor column is shuffled. The workflow saves predictions, model parameters, package versions, seed, metrics and charts. This makes its central results inspectable and repeatable. It does not constitute exhaustive hyperparameter optimization, calibrated risk estimation or statistical proof of superiority between closely performing algorithms.

## 4 Findings and discussion

### 4.1 Data quality and exploratory findings

The clearest data-quality finding is that the supplied CSV needs validation rather than extensive correction. All 5,000 source rows survive preparation. There are no recorded missing cells or exact duplicates, and no synthetic timestamps are added. The preparation output includes a split column for traceability, while prediction exports add a row identifier and model outputs. These added columns should not be confused with the original source dimensions. The instructor's question about data size is answered using the raw 5,000 by 13 schema.

The 323 leak-labelled rows represent 6.46% of the source, which establishes substantial class imbalance for this experiment. Descriptive plots compare feature distributions by synthetic label, and a correlation heatmap summarizes linear associations. These exhibits help identify relationships worth testing without establishing causal mechanisms. A correlation between pressure and Leakage_Flag, for example, may reflect the rule chosen by the generator rather than an independently discovered physical law. The figures therefore support model interpretation within the simulation.

The source includes industrial-style measurements, such as pump RPM and temperatures around the range visible in the supplied file. Those fields are not interchangeable with ordinary household smart-meter consumption. A building application would need to establish whether equivalent sensors exist and whether their units and operating ranges match the model contract. This is a substantive transferability issue. Renaming telemetry as building consumption would conceal that issue, while retaining the actual field names makes it reviewable.

### 4.2 Comparison with the majority baseline

The test set contains 989 observations, including 68 positive and 921 negative labels. The majority baseline classifies every observation as normal. It obtains approximately 93.12% accuracy while detecting none of the 68 leak-labelled observations. Its recall and F1 are zero. This result demonstrates the metric trap directly: a high accuracy value can coexist with failure to perform the business function that motivated the model. Reporting only accuracy would therefore mislead a nontechnical reader about the usefulness of this baseline.

Precision answers how many raised alerts match positive labels. Recall answers how many positive labels the model catches. F1 summarizes their balance, while false-positive rate measures the share of negative labels flagged incorrectly. These quantities use different denominators and should not be interchanged. In a maintenance setting, recall concerns missed problems and precision concerns wasted investigation. Neither automatically captures repair value, because the dataset lacks event severity, duration and the cost of an inspection.

### 4.3 XGBoost performance

At the validation-selected threshold of 0.5, XGBoost correctly flags 67 of the 68 positive test labels. It misses one positive label and incorrectly flags one of the 921 negative labels. Thus, it raises 68 alerts, 67 of which match a positive label. Precision and recall are both 67 divided by 68, approximately 98.53%, and F1 is the same. The false-positive rate is one divided by 921, approximately 0.109%. Overall accuracy is approximately 99.80%.

In plain terms, if the held-out synthetic sample were an inspection queue, the model would direct attention to almost every labelled leak while sending one unnecessary inspection and overlooking one labelled leak. This is an interpretation of the test confusion matrix, not a statement that real maintenance would achieve those numbers. Repeated rows from one leak event, different sensor prevalence or noisier labels could change operational workload considerably. The evidence supports a functioning classification pipeline and a clear demonstration, not automatic adoption.

The model's ranking measures are also strong, but they do not establish calibrated probabilities. A score of 0.9 indicates the classifier's output, not a proven 90% physical chance of leakage in an actual UAE pipe. The dashboard calls it a model score and retains a human-investigation message. This wording matters because a visually polished interface can create more confidence than its evidence warrants. The inference API also flags readings outside the training range to expose obvious extrapolation.

### 4.4 The simpler tree performs better

The depth-three decision tree identifies all 68 positive test labels and raises one false alert. Its precision is approximately 98.55%, recall is 100% and F1 is approximately 99.27%. It also wins the validation comparison. The model is therefore a credible alternative to the requested XGBoost implementation. The project does not hide that comparison or reconfigure the evaluation to force XGBoost to win. A baseline that nearly reproduces rule-generated labels is an important result in its own right.

The difference between these classifiers amounts to one additional detected positive in this test sample. With only 68 positive labels, that single case changes recall by approximately 1.47 percentage points. The result should be interpreted at the level of those counts rather than exaggerated into a universal conclusion about algorithm quality. No formal superiority test or independent external dataset supports such a conclusion here. The operational recommendation is to retain both candidates for a real pilot and prefer justified simplicity if performance remains similar.

### 4.5 Feature importance and stability

The validation permutation chart reports how much F1 changes when each input feature is shuffled. Features with larger decreases matter more to this fitted classifier under that experiment. It measures reliance on information in the observed validation sample, not a causal effect on physical leaks. Correlated or interchangeable features can spread importance between columns, and a feature with little measured contribution may still matter under real operating conditions absent from the synthetic source. The ranked values are supplied with repeat variability in the results file.

Grouped development cross-validation and zone-level test summaries provide additional perspectives on stability. Complete location codes remain separated during cross-validation. Zone summaries show counts and error rates within broad simulated groups. These checks can reveal an obvious concentration of failures, but the zones have no demonstrated physical representativeness. Passing them cannot establish transfer to new materials, building types or operating regimes. They strengthen internal reproducibility while leaving external validity as the main unresolved research issue.

### 4.6 Important drivers and error investigation

Flow rate and pressure dominate validation permutation importance in the completed run. Shuffling flow reduces F1 by approximately 0.747 on average, while shuffling pressure reduces it by approximately 0.702. Pump RPM produces a much smaller decrease, around 0.006. Operating hours and temperature have very small measured contributions, and vibration has no measured decrease in this experiment. These values describe the fitted model's dependence on the synthetic dataset. They do not establish that vibration or temperature lacks engineering importance in actual equipment.

The dominance of two variables, together with the shallow tree's strong performance, supports investigating whether a compact rule can reproduce most labels. That is a useful challenge to the need for a more complex algorithm. The project does not claim to recover the undisclosed generator exactly. A real pilot should compare simple engineering thresholds with both learned models, assess performance under noisy measurements and document disagreements. If the models merely approximate a clean artificial rule, their high scores could deteriorate substantially when the same boundary is blurred by real sensor variation.

The single false negative and single false positive deserve individual inspection rather than disappearance inside rounded percentages. The supplied prediction table makes both cases retrievable by comparing predicted_leak with Leakage_Flag in the test partition. A reviewer can inspect the associated pressure and flow values and consider whether they are close to a decision boundary. Such inspection is diagnostic rather than permission to tune on the held-out test cases. Altering the model specifically to correct those rows would require a new untouched evaluation sample.

### 4.7 Integration with documentary evidence

The internal findings align with external literature at the level of research design rather than identical scores. Pressure and flow-based methods are relevant to the leak-management literature, but the usefulness of a complete system depends on data acquisition and response processes. Strong synthetic performance alongside a slightly stronger shallow tree suggests the generator may contain simple separable relationships. This interpretation is consistent with the publisher's rule-label disclosure. It remains an inference because the exact generator rules have not been independently inspected.

A concise joint display connects evidence to decisions. The data audit finds no dates, so the report excludes a seven-month history claim. The model comparison finds an effective simple tree, so the pilot includes it alongside XGBoost. The publisher identifies synthetic labels, so high scores support workflow demonstration rather than field efficacy. Official DEWA information establishes an applicable smart-meter context, so the recommendation seeks real operational data instead of describing this CSV as utility data. No interviews were conducted or invented to strengthen this display.

### 4.8 Achievement of the proposal objectives

The project completes documented data preparation, model development, quantitative testing and an operational prototype. It also identifies where the original proposal remains only partly addressed. Historical building-consumption anomaly detection and earlier detection relative to current practice cannot be evaluated using this source. The final report therefore distinguishes completed technical work from the broader business ambition. This distinction is especially important when explaining why a high F1 score does not yet demonstrate reduced water demand or faster real maintenance response.

The main analytical contribution is a transparent and runnable demonstration that another person can inspect. The notebook includes short explanations, the local pipeline writes machine-readable evidence and the dashboard separates exploration from fixed test scores. These choices make the work easier to defend during assessment. They also create a practical starting point for future data collection because the missing evidence is explicit: time stamps, real locations, verified events, action logs and measured water outcomes.

## 5 AI business model and recommendations

### 5.1 Proposed operating model

The proposed service is a decision-support queue for a maintenance supervisor. Incoming validated telemetry would pass through a versioned model and create a possible-leak score. A supervisor would review the reading with equipment context and request investigation when warranted. A technician would record the observed cause and any repair. Those outcomes would feed future evaluation. The prototype demonstrates the score and review interface only. It does not connect sensors, create work orders, close valves or automatically notify customers.

The supplementary React dashboard presents fixed held-out test metrics, model comparisons, a pressure-flow scatter plot, permutation importance and a paginated inspection table. Filters select simulated zone, split and prediction status. A threshold slider changes exploratory classifications without rewriting the frozen test evaluation. CSV export preserves the selected records. A separate form scores one six-feature reading at the trained threshold. Clear synthetic-data labels remain visible so a user can distinguish demonstration results from genuine network monitoring.

The Streamlit dashboard adds a model selector, prediction form, explorer and document downloads. Both interfaces load saved results without retraining and share six-feature inference logic. The repository separates source, Colab, data, models, results and reports.

### 5.2 Recommendation one and two

First, secure a small authorized real-data pilot before investing in full deployment. The pilot should include timestamps, meter or asset identifiers, units, sensor quality indicators, verified leak events and inspection outcomes. Begin with a narrowly defined asset population rather than mixing residential meters with industrial pumping telemetry. An engineer should check whether the selected features exist and whether their ranges have physical meaning. The required deliverable is a validated data contract and a documented baseline for current investigation performance.

Second, compare the shallow tree and XGBoost against existing operational rules on the same future pilot period. Keep training data earlier than the evaluation interval and separate assets where generalization is required. Establish the main metric before inspecting pilot outcomes, considering both missed leaks and unnecessary visits. If the simple approach is equally useful, its easier explanation and maintenance may justify selection. The choice should reflect operational evidence rather than the fact that one algorithm was initially announced in a client conversation.

### 5.3 Recommendation three and four

Third, design the response workflow with maintenance staff. Agree who reviews alerts, which readings require a second measurement, when a technician investigates and how confirmed outcomes are recorded. The dashboard should show data freshness and equipment status when real telemetry becomes available. Repeated alerts from one unresolved event should be grouped to prevent workload inflation. These functions are future pilot requirements rather than features falsely attributed to the current static-data dashboard. Their purpose is to connect detection to action.

Fourth, monitor quality and model performance after deployment. Review sensor units, missingness, operating ranges, alert volumes and confirmed incident outcomes. Establish a process to pause automated scoring when inputs fail validation and to compare a new model against the existing one before replacement. Record model version, threshold and input schema with each operational result. Such practices support accountability without making this small project unnecessarily complex. They should be introduced in proportion to the risk and scale of the real application.

### 5.4 Roadmap and ownership

A proposed six-week field-pilot roadmap begins with two weeks of data access, engineering review and event definition. Weeks three and four establish a clean chronological dataset and baseline rules, with model development limited to the agreed asset scope. Week five runs both models in shadow mode while staff review a sample of predictions. Week six reconciles confirmed incidents, workload and estimated value. These are recommended future activities, not completed work. The current course project provides reusable components for that process.

An operational sponsor should own the business decision and determine whether the benefit warrants further investment. A data steward should maintain definitions and access permissions. An analyst should own reproducibility and model evaluation. A maintenance supervisor should determine investigation practice and verify outcomes. IT should manage authentication, hosting and integration if the pilot progresses. Assigning these responsibilities matters more than adding a complex server architecture to an unvalidated classifier. The present implementation uses a single Python server and static React build for portability.

### 5.5 Pilot decision and risk controls

The proposed pilot should have explicit continuation criteria agreed with its operational sponsor. These might require improvement over current rules on verified incidents, an inspection workload staff can manage and evidence that repairs reduce avoidable loss. Numerical targets should be set from business capacity and incident cost before outcomes are examined. The course prototype does not supply those targets because its synthetic rows contain no workload or financial measurements. That omission is preferable to inventing an operational success threshold after observing a high model score.

Risks include sensor failure, incorrect units, repeated alerts, overly confident presentation and drift in operating conditions. The implementation addresses a limited subset through schema validation, training-range warnings and clear synthetic-data disclosure. The remaining risks require field processes. Staff should verify sensor calibration, group related readings into incidents and record whether an alert led to a confirmed repair. Model versioning and a simple fallback rule would let a team continue work while a suspect model or input feed is investigated. These controls connect analytical responsibility to everyday maintenance practice.

### 5.6 Illustrative economics

The financial analysis is a scenario, not an estimate derived from this CSV. Assume a pilot identifies and successfully repairs 20 additional leaks annually, each averaging 0.5 cubic metres per day for 30 avoidable days. Avoided volume would be 20 multiplied by 0.5 multiplied by 30, or 300 cubic metres. At an assumed marginal value of AED 10 per cubic metre, water-related benefit would be AED 3,000 annually. Every input is an illustrative assumption requiring replacement with verified local information.

Assume additionally AED 12,000 of avoided damage or staff cost, annual monitoring cost of AED 6,000 and incremental investigation or repair cost of AED 4,000. Total assumed benefit becomes AED 15,000 and recurring cost AED 10,000, producing an illustrative annual net benefit of AED 5,000. With a one-time setup cost of AED 15,000, the simplified payback would be three years. First-year return, including setup, would be negative 40%. These figures deliberately show that a promising detector need not yield immediate positive financial return.

If successfully repaired additional leaks fell to ten, the assumed water benefit would halve to AED 1,500. If avoided damage were zero, the model could be technically effective while the small deployment remained uneconomic. Conversely, a high-value avoided incident could dominate water savings. This sensitivity argues for measuring event value and marginal response cost rather than multiplying classifier accuracy by an arbitrary savings percentage. No scenario should be described as actual DEWA savings, a quotation from a supplier or a guaranteed return.

## 6 Conclusion and limitations

The project delivers a reproducible leak-classification workflow, an explanatory notebook and an interactive dashboard. The audit confirms 5,000 synthetic observations, 13 source columns and six model inputs, with no missing cells or exact duplicates. XGBoost detects 67 of 68 held-out positive labels with one false alert, while the shallow tree performs slightly better. These findings establish a successful technical demonstration and the value of reporting a meaningful baseline. They do not establish which model will perform best in a real UAE deployment.

The most important limitation is the rule-generated synthetic source. The dataset has no timestamps, independently confirmed physical events, building classifications, leak durations or observed repair outcomes. Simulated geography cannot establish representative coverage of UAE assets. The location-based split prevents direct reuse of location codes across partitions but cannot eliminate shared generator assumptions. With only 68 positive test cases, small count differences produce noticeable metric changes. Model scores remain uncalibrated for real-world use, and all financial benefits remain assumptions.

The next research step is an authorized field pilot with a clear data contract, chronological evaluation and recorded maintenance outcomes. The simple tree, XGBoost and existing rules should be compared on the same evidence. Success should mean a useful improvement in investigation and verified water outcomes at an acceptable cost. This keeps the project connected to UAE water-management priorities and the UN Water Conference context while preserving a clear boundary between completed prototype work and the evidence still needed for operational adoption.

## References

Dubai Electricity and Water Authority. (2024, July 23). DEWA achieves 100% smart water meter installation in Dubai. https://www.dewa.gov.ae/en/about-us/media-publications/latest-news/2024/07/over-a-million-smart-water-meters-in-dubai-with-100

Ghamkhar, H., Jalili Ghazizadeh, M., Mohajeri, S. H., Moslehi, I., & Yousefi-Khoshqalb, E. (2023). An unsupervised method to exploit low-resolution water meter data for detecting end-users with abnormal consumption: Employing the DBSCAN and time series complexity. Sustainable Cities and Society, 94, Article 104516. https://doi.org/10.1016/j.scs.2023.104516

Kanyama, M. N., Bhunu Shava, F., Gamundani, A. M., & Hartmann, A. (2025). AI-driven anomaly detection in smart water metering systems using ensemble learning. Water, 17(13), Article 1933. https://doi.org/10.3390/w17131933

Rajan, G., & Li, S. (2025). A systematic literature review on flow data-based techniques for automated leak management in water distribution systems. Smart Cities, 8(3), Article 78. https://doi.org/10.3390/smartcities8030078

Talha97s. (2026). Smart water leak detection dataset [Data set]. Kaggle. https://www.kaggle.com/datasets/talha97s/smart-water-leak-detection-dataset

United Nations. (2026). 2026 United Nations Water Conference. https://www.un.org/en/civil-society/2026-united-nations-water-conference

Wilhelm, S., Kasbauer, J., Jakob, D., Elser, B., & Ahrens, D. (2023). Exploiting smart meter water consumption measurements for human activity event recognition. Journal of Sensor and Actuator Networks, 12(3), Article 46. https://doi.org/10.3390/jsan12030046

Zuñiga-Uribe, M., Rojas-Galván, R., Álvarez-Alvarado, J. M., Aviles, M., Pérez-Soto, G. I., & Pérez-Moreno, V. (2026). Artificial intelligence in water distribution networks: A systematic review of models, input variables, databases, and output strategies for leak detection. Smart Cities, 9(3), Article 45. https://doi.org/10.3390/smartcities9030045

## Appendices

The accompanying repository contains the raw and prepared CSVs, data audit, full cleaning log, grouped split membership, model configurations, validation threshold comparison, test metrics, feature permutation results, zone summaries and figures. The self-contained Colab notebook reproduces the analysis. The dashboard and API provide an inspection interface and single-reading demonstration. Read the test record and handover instructions for verification performed and remaining environment limits. The report is an editable review draft; the student should verify its interpretation, incorporate faculty feedback, complete cover details and make an accurate AI-use disclosure before submission.
