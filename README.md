# RaPP balanced Colab evaluation
Open the notebook in Colab, run all cells and upload this ZIP. Local use with PyTorch installed: pip install -r requirements.txt then python run.py eval.

The original RaPP_GPU_Balanced selection was frozen once using Python random.Random(42), sampling 254 test records without replacement per inferred model in the original order after sorting by sample name. The five model names are hypotheses inherited from that archive. The measured latencies are from the prepared DIPPM A100 dataset. Graph keys and static row numbers in data/ground_truth.csv locate the original tensors. No runtime architecture lookup or separate split file is needed. Keep those graph references intact. The original Jetson CPU checkpoint and graph pack are unchanged. The runner scores the selected records directly, so floating-point rounding may differ from scoring all graphs first.

Each run writes predictions_vs_ground_truth.csv followed by balanced_table.csv and prints per-model MAE and MAPE. The input ground_truth.csv contains the selected measured values only alongside the fields needed to identify workloads.

DIPPM data by Karthick Panner Selvam and Mats Brorsson, Euro-Par 2023, https://github.com/karthickai/dippm and https://doi.org/10.1007/978-3-031-39698-4_1. Original license text included in data/.

RepVGG-B3g4 uses four separate, uncalibrated user A100 latencies from data/repvgg_ground_truth.csv. Batch 8 and 32 graph inputs use the archived batch-64 topology with scaled batch and MAC fields. The other two are archived. This sixth row is outside the balanced DIPPM cohort. The saved RepVGG values are checked only after inference within 0.001 ms. See repvgg_verification.csv.
