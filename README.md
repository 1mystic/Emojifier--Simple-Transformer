# Transformer from Scratch for Text-to-Emoji Translation

This project is a from-scratch implementation of the Transformer architecture in PyTorch, designed for the task of translating short text phrases into corresponding emojis. The model is based on the encoder-decoder structure described in the seminal paper, "Attention Is All You Need."

The primary goal of this repository is to provide a clear, educational, and functional implementation of the Transformer, demonstrating its core components on a simple and intuitive task.

---

## Key Features

- **Full Encoder-Decoder Architecture**: A complete implementation of the Transformer model, including separate Encoder and Decoder stacks.
- **Core Components Built from Scratch**:
  - Scaled Dot-Product Attention
  - Multi-Head Attention
  - Sinusoidal Positional Encoding
  - Position-wise Feed-Forward Networks
- **Custom Dataset Handling**: Includes scripts for processing a JSON-based dataset for the emojify task.
- **Training and Inference**: A complete training loop with AdamW optimizer, cross-entropy loss, and a greedy decoding implementation for inference.
- **Attention Visualization**: A utility to visualize the encoder's self-attention weights, providing insight into what the model "focuses on" in the input sequence.

---


## Setup and Usage

### Prerequisites

- Python 3.7+
- PyTorch
- Jupyter Notebook or JupyterLab
- Matplotlib (for visualization)

### Installation

1.  Clone the repository to your local machine:
    ```bash
    git clone https://github.com/1mystic/Emojifier--Simple-Transformer
    cd Emojifier--Simple-Transformer
    ```

2.  Install the required Python packages. It is recommended to use a virtual environment.
    ```bash
    pip install torch notebook matplotlib
    ```

### Running the Project

1.  Launch the Jupyter Notebook server:
    ```bash
    jupyter notebook
    ```

2.  Open the `Transformer_Emojify_From_Scratch.ipynb` file in your browser.

3.  Execute the cells sequentially to:
    - Load and process the dataset.
    - Define the Transformer model components.
    - Train the model on the emojify task.
    - Evaluate the model's performance and run inference on new phrases.
    - Visualize the attention mechanism.

---

## Model Architecture

The model strictly follows the original Transformer design.

- **Encoder**: Composed of a stack of `N` identical layers. Each layer contains a multi-head self-attention mechanism followed by a position-wise feed-forward network. Layer normalization and residual connections are applied around each sub-layer.
- **Decoder**: Also composed of a stack of `N` layers. In addition to the self-attention and feed-forward sub-layers, the decoder incorporates a third sub-layer that performs multi-head attention over the output of the encoder stack. The self-attention mechanism in the decoder is masked to prevent positions from attending to subsequent positions.
- **Embeddings**: A character-level embedding layer converts input tokens into vectors of dimension `d_model`. Sinusoidal positional encodings are added to these embeddings to inject information about the relative or absolute position of the tokens.

---

## Dataset

The model is trained on a custom `emoji.json` dataset. This file contains a dictionary of categories, where each category maps a list of text phrases to a target emoji string.

**Example Entry:**
```json
"baking": {
  "phrases": [
    "time to bake cookies",
    "preheating the oven",
    "flour everywhere"
  ],
  "emoji": "🥖🍰"
}
```
The notebook includes preprocessing steps to clean, consolidate, and tokenize this data for training.

## Acknowledgements  

This implementation is heavily inspired by the original research paper:  

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. [*Attention Is All You Need*](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf). In *Advances in Neural Information Processing Systems* 30.  
