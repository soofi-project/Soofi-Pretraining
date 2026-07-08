# Soofi Pretraining

This repository contains scripts, documentation, debugging, etc. of the pretraining for the [Soofi project](https://www.soofi.info/). The current code release contains the complete codebase used for training Soofi S a 30B model based on Nvidia's Nemotron 3 Nano architecture.

The relevant training code can be found in:

**Preprocessing**
- [src/preprocessing](src/preprocessing) — corpus construction, filtering, tokenization, and mixture assembly

**Training**
- [pretraining/08_nemotron_3_nano_on_20T](pretraining/08_nemotron_3_nano_on_20T)
- [midtraining/02_nemotron_3_nano_annealing](midtraining/02_nemotron_3_nano_annealing)
- [midtraining/03_nemotron_3_nano_more_annealing](midtraining/03_nemotron_3_nano_more_annealing)
- [midtraining/04_nemotron_3_nano_final_annealing](midtraining/04_nemotron_3_nano_final_annealing)
- [midtraining/01_nemotron_3_nano_long_context_training](midtraining/01_nemotron_3_nano_long_context_training)

Tech report and model weights coming soon.
