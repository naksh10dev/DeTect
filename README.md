# DeTect: GNN-Based Screening for Neurodegenerative Disorders

DeTect is an advanced Graph Neural Network (GNN) framework designed for the rapid classification of Alzheimer's Disease (AD) and Frontotemporal Dementia (FTD). By leveraging cortical thickness data, the system identifies surrogate biomarkers often invisible to the human eye.

## 🧬 Scientific Methodology
Unlike standard CNNs that analyze raw pixels, DeTect utilizes **Graph Neural Networks** to model the brain's structural connectivity. 



- **Data Extraction:** Utilizes FreeSurfer for cortical thickness measurement across 1162 regions.
- **Graph Generation:** Converts 1D data into 2D network graphs using GrayNet, where nodes represent brain regions and edges represent structural correlations.
- **Architecture:** Employs a **DenseSAGEConv** layer and **DiffPool** (Differential Pooling) to learn hierarchical representations of the brain's topology.

## 📊 Performance
- **Alzheimer's (AD) Accuracy:** ~84%
- **Frontotemporal Dementia (FTD) Accuracy:** ~86%

## 🚀 Getting Started
1. **Clone the repository:**
   `git clone https://github.com/naksh10dev/DeTect.git`
2. **Install dependencies:**
   `pip install -r requirements.txt`
3. **Run the application:**
   `python app.py`

## 🛠️ Tech Stack
- **Backend:** Python (Flask)
- **Deep Learning:** PyTorch, PyTorch Geometric (GNN)
- **Processing:** NetworkX, NumPy, Pandas