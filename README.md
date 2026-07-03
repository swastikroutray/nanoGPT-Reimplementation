# nanoGPT-Reimplementation

A PyTorch implementation of a character-level GPT language model. This project explores how Transformer-based language models learn to generate Shakespearean text by training on *Romeo and Juliet*.

---

## Project Overview

The objective of this project was to understand the complete pipeline of training a GPT-style language model from scratch rather than using pre-trained models.

The implementation includes:

* Character-level tokenization
* Token and positional embeddings
* Multi-Head Self-Attention
* Feed Forward Networks
* Residual Connections
* Layer Normalization
* Transformer Blocks
* Autoregressive text generation
* Model training and evaluation using PyTorch

The model was trained on the text of **Shakespeare's *Romeo and Juliet***, learning to predict the next character in a sequence.

---

## Dataset

**Dataset:** Shakespeare - *Romeo and Juliet*

The model was trained on a character-level representation of the play, enabling it to generate text in Shakespearean style after training.

---

## Technologies Used

* Python
* PyTorch
* Jupyter Notebook

---

## Training Configuration

Some of the important hyperparameters explored during training include:

* Transformer Blocks
* Attention Heads
* Embedding Dimension
* Training Iterations

The objective was to observe how each parameter affected both training and validation performance.

---

# Experimental Results

## 1. Baseline Model

### Training Loss

```
1.4714
```

### Validation Loss

```
1.6927
```

### Sample Output

```text
MERCUTIO.
Madam, be Nurse.

JULIET.
My hath besty, awhout that learn, If there loves my thanishmenbretter thy be, a move house like.
That a seember it a doughbe foob.

MERCUTIO.
Goo, his haste, namine me.
```

### Observation

The baseline model successfully learned basic Shakespearean formatting such as character names, dialogue structure, and sentence beginnings. However, generated words were still mostly nonsensical, indicating the model had only partially captured the language distribution.

---

## 2. Increasing Transformer Blocks (6 Layers)

### Training Loss

```
1.4349
```

### Validation Loss

```
1.6759
```

### Sample Output

```text
BENVOLIO.
I doom thou not pustany the hall be sodow,
Rith Juliet, go fand wrench eart’st adions.
A gone, thy hastance whole his night.
Be we for it that we shall the shenfiging Gives love.
```

### Observation

Increasing the number of Transformer blocks improved both training and validation loss.

The generated text became noticeably more structured and coherent, showing better sentence flow and improved understanding of dialogue patterns. This suggests that deeper Transformer architectures allow the model to learn richer contextual relationships.

---

## 3. Increasing Attention Heads (8 Heads)

### Training Loss

```
1.4804
```

### Validation Loss

```
1.6971
```

### Sample Output

```text
BENVOLIO.
I stay thou not put any there.
That Romeo, Romeo, bane!
You qencurty.
Ses quig and.
```

### Observation

Increasing the number of attention heads did not significantly improve performance.

Although the model had more attention mechanisms available, the relatively small dataset limited the benefit of additional heads. The generated text remained similar to the baseline, indicating diminishing returns for this dataset size.

---

## 4. Increasing Embedding Dimension (256)

### Training Loss

```
1.1719
```

### Validation Loss

```
1.7316
```

### Sample Output

```text
ROMEO.
No that I'll say you love a men.
Hie in never shurs'd,
Alack the sun as I will came.
Ah mee this same here artiff she pens mint shalls share
```

### Observation

Increasing the embedding dimension substantially reduced the training loss but increased the validation loss.

This indicates that the model began to overfit the training data. A larger embedding space allowed the model to memorize training examples more effectively without improving its ability to generalize to unseen data.

---

## 5. Increasing Training Iterations (10,000)

### Training Loss

```
1.3125
```

### Validation Loss

```
1.6883
```

### Sample Output

```text
FRIAR LAWRENCE.
Hate, they scape to world his night
craves from titties up be forbid,
held is not fares hours
```

### Observation

Training for more iterations further reduced the training loss, while validation performance remained unstable.

This suggests that prolonged training without additional regularization or more data leads to overfitting rather than better generalization.

---

# Overall Conclusions

From these experiments, several important observations were made:

* Increasing the number of Transformer blocks improved both training and validation performance, making it the most effective architectural modification.
* Simply increasing the number of attention heads did not provide meaningful improvements on this relatively small dataset.
* Larger embedding dimensions increased the model's capacity but also increased the risk of overfitting.
* Longer training reduced training loss but did not consistently improve validation performance, highlighting the importance of balancing model capacity and training duration.
* Validation loss is a better indicator of generalization than training loss alone.

---

# Future Improvements

Possible extensions of this project include:

* Training on the complete Shakespeare corpus
* Implementing learning rate scheduling
* Adding dropout regularization
* Training on larger datasets
* Experimenting with different optimizers
* Scaling to larger GPT architectures
* Implementing Byte Pair Encoding (BPE) tokenization
* Comparing character-level and subword-level language models

---

# Acknowledgements

This project is based on **Andrej Karpathy's nanoGPT** educational implementation and was developed as a learning project to understand the internal workings of Transformer-based language models and autoregressive text generation.
