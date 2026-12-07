# Dataset provenance

Source: Talha97s. Smart Water Leak Detection Dataset. Kaggle. https://www.kaggle.com/datasets/talha97s/smart-water-leak-detection-dataset

Downloaded for this project on 8 December 2026. API metadata reports last update 20 May 2026 and licence name MIT. The source archive and API metadata were retrieved from public Kaggle endpoints. The repository records the CSV checksum in `outputs/audit.json`. The transfer archive contains the original CSVs and metadata. The publisher has not supplied an independent generator or exact label thresholds in the metadata inspected here.

The subtitle says real-world, but the description explicitly states synthetically generated sensors and rule-based leak labels. Treat the description as the provenance disclosure. GPS points simulate locations. Location codes repeat across readings but do not establish independent physical pipelines. Temperatures are industrial-like and not validated as residential water temperatures.

There is no date or time column. The dataset's publication age is not an observation period. Do not describe it as seven months of recorded consumption. Do not sum L/min values to claim a measured water volume without sampling intervals.

The unit-labelled file is authoritative for this implementation. Both source CSVs represent the same 5,000 observations. Append neither to the other. The model has six sensor inputs, one binary target and six excluded identifier/geographic fields.

Kaggle metadata records MIT as the dataset licence. No standalone upstream copyright notice was supplied in the downloaded archive; retain attribution and verify the live dataset licence before redistribution beyond this client handover. The project's software licence does not replace the data publisher's terms.
