<img src="docs/images/readme.png" alt="MC-LDM"/>

<p align="center">
    <strong>Multimodal-Conditioned Latent Diffusion Models for Spatiotemporal Brain MRI Forecasting</strong><br/>
    <a href="https://scholar.google.com/">Anonymized Authors</a><br/>
</p>

<div align="center">
    <a href="https://img.shields.io/badge/Python-3.12%2B-blue"><img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg" alt="Python"></a>
</div>
<br/>

Characterizing individual progression in Alzheimer’s Disease (AD) is critical for early diagnosis and monitoring. Brain MRI forecasting, which allows personalized predictions of future structural brain changes, has advanced significantly in recent years. However, the integration of multimodal data remains underexplored despite its potential to improve predictive accuracy. For example, tau-PET imaging provides insight into AD pathology but is limited in clinical practice due to high costs and restricted accessibility. In this work, we propose a Multimodal-Conditioned Latent Diffusion Model (MC-LDM), a novel framework for patient-specific MRI synthesis that leverages multimodal data during training but requires only widely available clinical data at inference. Our contributions are threefold: (1) a novel Latent Diffusion Model (LDM) fine-tuned via Low-Rank Adaptation (LoRA) for data-efficient learning; (2) a conditioning mechanism that incorporates multimodal data---mean tau uptake, Clinical Dementia Rating (CDR) Global scores, APOE4 status, and MRI-derived volumes---to guide model training by exploiting molecular and clinical information; and (3) auxiliary predictive models that estimate regional tau uptake and CDR scores from MRI features and patient covariates, removing the need for the related clinical assessments at inference. We train MC-LDM on 1,355 visits from 852 patients in the ADNI dataset, with aligned MRI, tau-PET, CDR Global score, and APOE4 status. Quantitative evaluations using an independent test set of 664 visits containing only MRI and APOE4, demonstrate that MC-LDM reduces average regional volumetric MAE by 12% compared to the best baseline. Our approach enables accurate, patient-specific forecasting of AD progression from MRI and APOE4 alone, facilitating earlier intervention while eliminating the need for costly clinical assessments.

## Installation

_Instructions will be uploaded upon acceptance._

## Training

_Instructions will be uploaded upon acceptance._

## Inference

_Instructions will be uploaded upon acceptance._

## Pre-trained Models

_Instructions will be uploaded upon acceptance._

## Citation

Please, reference this publication if you find this code useful:

```bib
[wip]
```
