# Between-The-Dots
The project on generation of new images from empty spaces

Between The Dots is an interactive visual analytics system for synthesizing images from locations in a 2D projection of a high-dimensional latent space. Select a point between existing samples, inspect the nearby reference images, and adjust how much each reference contributes to the generated image. The system supports **lung CT slices, human faces, and animal images**.

## How it works

1. **Explore a projection.** View reference images as points in a 2D projection using PCA, t-SNE, or UMAP.
2. **Select a location.** Click anywhere in the projection to retrieve nearby reference samples.
3. **Estimate a latent vector.** The system initializes the reference weights using inverse distances in the projection, then interpolates the corresponding vectors in the original latent space.
4. **Generate and refine.** A domain-specific decoder generates an image from the estimated vector. Adjust the reference weights to steer the result. The lung CT workflow also supports an optional refinement step.

## Repository layout

| Path | Purpose |
| --- | --- |
| `backend/app.py` | Main Python backend application |
| `backend/decode_latent_vector.py` | Latent-vector decoding |
| `backend/face_workspace.py` | Backend logic for the face workspace |
| `backend/animal_workspace.py` | Backend logic for the animal workspace |
| `backend/plausibility.py` | Plausibility scoring |
| `backend/build_plausibility_reference_index.py` | Builds the reference index used for plausibility scoring |
| `backend/train_plausibility_head.py` | Trains the plausibility head |
| `backend/train_plausibility_pipeline.py` | Runs the plausibility training pipeline |
| `backend/models/` | Model assets and precomputed reference embeddings |
| `frontend/index.html` | Main interface and lung CT workspace |
| `frontend/face.html` | Face workspace |
| `frontend/animal.html` | Animal workspace |
| `frontend/cluster_analysis.html` | Cluster analysis view |
| `frontend/js/` | Projection, visualization, interaction, and API client code |
| `frontend/analysis-data/` | Feature tables for the cluster analysis view |

## Run locally

Clone the repository:

```bash
git clone https://github.com/Rikathi/Between-The-Dots.git
cd Between-The-Dots
```

### Backend

The backend application is in `backend/app.py`. Set up a Python environment with the packages imported by the backend and make the model and reference assets available at the paths expected by the application. If `app.py` is configured to start the server directly, run it from the `backend` directory:

```bash
cd backend
python app.py
```

Use the address printed by the backend to verify that it matches the API URL configured in `frontend/js/api.js`.

### Frontend

In a second terminal, start a local web server from the repository root:

```bash
python -m http.server 8000 --directory frontend
```

Open [http://localhost:8000](http://localhost:8000) in your browser. Keep the backend running when using interactive synthesis.

## Research use

Between The Dots is a research prototype for exploring how projected neighborhoods and reference weights influence image synthesis. The lung CT workspace is intended for research and visual exploration.

## Author

Rikathi Pal · Department of Computer Science, Stony Brook University
