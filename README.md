# Transformer GPT From Scratch

This project implements a GPT-style transformer model from scratch using PyTorch. The implementation progresses from a simple bigram language model to a full transformer architecture, demonstrating the evolution of language modeling techniques. The models are trained on the OpenWebText dataset at the character level and can generate text based on prompts.

## Pure PyTorch Implementation

A key feature of this project is that the transformer architecture is implemented entirely from scratch using only PyTorch's basic building blocks:

- No use of pre-built transformer modules or high-level APIs like `nn.TransformerEncoder`
- All attention mechanisms are manually implemented using basic matrix operations
- Custom implementation of multi-head attention, positional embeddings, and feed-forward networks
- Hand-crafted causal masking for autoregressive generation
- Direct implementation of all mathematical operations described in the "Attention Is All You Need" paper

This approach provides complete transparency into the inner workings of transformer models and demonstrates a deep understanding of the architecture's fundamentals.

## Project Structure

- `training.py`: Script to train the GPT transformer model from scratch
- `run.py`: Script to run inference with a trained model
- `data_preprocess.py`: Script to preprocess the OpenWebText dataset
- `bigram.ipynb`: Jupyter notebook implementing a simple bigram language model
- `models/`: Directory for model checkpoints (not included in repository due to size)
- `processed/`: Directory containing processed data files (not included in repository due to size)
- `data/`: Directory containing the raw OpenWebText dataset

## Model Architectures

### Bigram Language Model

The project starts with a simple bigram language model (`bigram.ipynb`), which demonstrates the fundamentals of neural language modeling:

- Uses a single embedding layer that maps each token directly to logits for the next token
- Dimensionality: Input token → Embedding(vocab_size, vocab_size) → Output logits
- Training objective: Cross-entropy loss between predicted and actual next tokens
- Generation: Autoregressive sampling using softmax probabilities
- Theoretical foundation: Models P(token_t | token_{t-1}), capturing only immediate token transitions

### Transformer GPT Model

The main implementation is a GPT-style transformer architecture with:

- **Embedding Layers**:
  - Token embeddings: Maps input tokens to n_embd dimensional vectors
  - Position embeddings: Encodes positional information up to block_size context length

- **Multi-head Self-attention**:
  - Scaled dot-product attention: (Q·K^T)/√d_k followed by softmax
  - Causal masking: Ensures autoregressive property by preventing attention to future tokens
  - Multiple attention heads: Allows the model to attend to different representation subspaces
  
- **Feed-forward Networks**:
  - Two linear transformations with ReLU activation
  - Expansion factor: 4x the embedding dimension
  
- **Layer Normalization**:
  - Applied before attention and feed-forward blocks
  - Helps stabilize training by normalizing activations
  
- **Residual Connections**:
  - Skip connections around attention and feed-forward blocks
  - Facilitates gradient flow during backpropagation

## Training

The training process implements several key techniques for effective language model training:

### Data Handling
- Memory-mapped file access for efficient handling of large datasets
- Random chunk sampling to provide diverse training examples
- 90/10 train/validation split for monitoring generalization

### Optimization
- AdamW optimizer with weight decay for regularization
- Learning rate of 3e-4 (standard for transformer models)
- Dropout rate of 0.2 for regularization
- Periodic evaluation on validation set to monitor overfitting

### Training Command

```bash
python training.py -batch_size 32 -block_size 128 -max_iters 5000
```

Parameters:
- `batch_size`: Number of sequences per batch
- `block_size`: Context length for the transformer (maximum tokens to consider)
- `max_iters`: Number of training iterations

### Hyperparameters

Key hyperparameters in the implementation:
- `n_embd`: Embedding dimension (384 by default)
- `n_head`: Number of attention heads (1 by default, can be increased)
- `n_layer`: Number of transformer blocks (1 by default, can be increased)
- `dropout`: Dropout probability for regularization (0.2 by default)

### Model Checkpoints

After training, model checkpoints are saved to the `models/` directory. Due to their large size, these files are not included in the repository. You'll need to train your own model or download pre-trained checkpoints separately.

## Inference

The model uses autoregressive generation to produce text continuations. The inference process includes:

- Loading a pre-trained model from the `models/` directory
- Encoding input text to token indices
- Generating new tokens one at a time using the transformer model
- Applying numerical stability techniques during sampling:
  - Temperature scaling to control randomness
  - NaN/Inf value handling
  - Probability distribution validation

### Running Inference

```bash
python run.py -batch_size 1 -block_size 128 -max_iters 1
```

After loading, the script will prompt you for input text and generate a continuation based on the provided context.

## Technical Approach

### Character-Level Tokenization

This implementation uses character-level tokenization rather than subword or word-level tokenization. This approach has several interesting properties:

- Eliminates out-of-vocabulary issues completely
- Requires longer sequence lengths to capture the same context
- Produces a smaller vocabulary size (typically a few hundred tokens)
- Allows the model to learn character-level patterns and morphology

### Memory Efficiency

The implementation includes several optimizations for memory efficiency:

- Memory-mapped file access for handling large datasets without loading them entirely into RAM
- Random chunk sampling during training rather than processing the entire dataset sequentially
- Efficient tensor operations and gradient accumulation

### Model Scaling

The model is designed to be scalable by adjusting hyperparameters:

- Increasing `n_layer` adds more transformer blocks for deeper networks
- Increasing `n_head` allows for more parallel attention mechanisms
- Increasing `n_embd` enlarges the embedding dimension for richer representations
- Adjusting `block_size` changes the context window length

## Data Preprocessing

The project uses the OpenWebText dataset, which is preprocessed using the `data_preprocess.py` script. The preprocessing steps include:

1. Decompressing the OpenWebText files
2. Splitting the data into training and validation sets
3. Building a vocabulary file

### Generating Processed Data Files

Due to their large size, the processed data files (`processed/output_train.txt` and `processed/output_val.txt`) are not included in this repository. You'll need to generate them yourself by running the data preprocessing script:

```bash
python data_preprocess.py
```

This will create the necessary processed data files in the `processed/` directory. Note that you'll need the raw OpenWebText dataset in the `data/openwebtext/` directory first. If you don't have the dataset, you can download it from [the official source](https://skylion007.github.io/OpenWebTextCorpus/) or use a smaller text dataset for testing purposes.

## Requirements

- PyTorch
- tqdm
- lzma

## License

MIT
