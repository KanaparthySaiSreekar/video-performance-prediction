# Video Performance Prediction

A PyTorch research project that predicts how a marketing video might perform, from how its visuals change second by second plus the context it is posted in.

## Idea

Two towers are kept separate and joined late, so context such as platform or posting time cannot leak into what the model learns from the visuals:

- **Visual tower:** VideoMAE features over time, through a temporal transformer with attention pooling. This is meant to capture the opening hook, pacing and fading novelty.
- **Context tower:** platform, posting time and past metrics.
- **Output heads:** engagement score, pairwise ranking, performance tier (low, medium, high, viral), view count and view tier.

An optional step asks an OpenAI model to explain a prediction in plain language.

## Status

Research prototype. **Training uses synthetic data** from `src/data/synthetic_generator.py`, so the numbers show that the pipeline works, not that it predicts real videos. Real use needs a labelled dataset. No trained weights are included.

## Run it

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

python scripts/demo.py --synthetic                          # no GPU or video needed
python scripts/train.py --epochs 50 --batch_size 32         # train on synthetic data
python scripts/predict_video.py path/to/video.mp4 --explain # --explain needs an OpenAI key
tensorboard --logdir logs/
```

A GPU with about 6 GB of memory is recommended for VideoMAE features.

## Tests

```bash
pytest tests/ -v
```

## Documentation

- [TRAINING_GUIDE.md](TRAINING_GUIDE.md): training options
- [DOCUMENTATION.md](DOCUMENTATION.md): full reference
- [Temporal_Dynamics_Modular_Prediction.pdf](Temporal_Dynamics_Modular_Prediction.pdf): project write-up
