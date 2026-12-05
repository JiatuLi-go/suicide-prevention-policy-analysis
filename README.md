# Suicide Prevention Policy Analysis

**Paper**

How governments design suicide prevention policies: A cross-national analysis of priorities and implementation provisions

## Repository structure

- [`data/country_level_data.xlsx`](data/country_level_data.xlsx) contains the country-level summary measures.
- [`data/policy_corpus/`](data/policy_corpus/) contains the inventory of included policy documents.
- [`data/topic_classification/`](data/topic_classification/) contains the experts’ topic and recursive subtopic classifications and the final topic mapping.
- [`data/who_semantic_similarity/`](data/who_semantic_similarity/) contains expert assessments of matches to the WHO reference texts and materials for the similarity-threshold analysis.
- [`data/implementation_coding/`](data/implementation_coding/) contains the coding prompt, model outputs and expert annotations for the three implementation indicators.
- [`code/`](code/) contains the Python scripts, model settings and dependencies for multilingual topic modelling and its numerical checks. The scripts use a separate archive of processed modelling inputs.
