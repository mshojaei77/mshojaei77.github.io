---
layout: book-chapter
lang: en
book_id: llm-engineering
chapter_number: 2
book_order: 2
book_status: published
title: "Machine Learning Foundations for LLM Engineers"
description: "tensors, representations, similarity, generalization, overfitting, data splits, leakage, distribution shift, calibration"
permalink: /book/ml-foundations/
nav_exclude: true
---
# Machine Learning Foundations for LLM Engineers

In Chapter 1, the Moon follow-up worked when the application sent the earlier exchange. In a fresh chat, the model had no explicit reference for “it.” What changed between the two requests? The input changed. The numbers the model learned during training didn't.

That distinction gets more useful once we can see what those numbers do. We'll follow a small set of numbers through a model, then look at what a good prediction on a training example tells us about a new one. You only need arithmetic and basic algebra. Chapter 1's distinction between a request and a conversation is enough background.

## 2.1 How machines learn

Imagine a spam filter that flags an email whenever it contains “free.” That rule is easy to inspect. It also flags a message saying “Are you free on Friday?” We could add an exception, then another one for the next email that breaks the rule.

A learned filter starts with examples of messages and their labels. Instead of writing a separate rule for every phrasing, we choose a model whose behavior depends on adjustable numbers. A training procedure uses the examples to adjust those numbers so the model performs better on the training task. Whether it improves on new messages is a separate question.

A **model** here is a function that takes an input and produces an output. A **parameter** is a number that helps determine the function's behavior. In a neural network, many of these numbers are called weights and biases. Think of adjustable dials, with one important difference. A training algorithm adjusts the numbers automatically; nobody turns billions of dials by hand. We'll leave the details of how it chooses each adjustment to Chapter 24.

We can write the function as f(x; θ). Here x is the input, θ stands for the collection of parameters, and f is the computation. Changing x can change the result even when θ stays the same. Training changes θ; a normal model call uses the current θ.

**Training** changes parameters using data. **Inference** uses the trained parameters to compute an output for an input. In the ordinary inference setting, the parameters stay fixed. A system can separately run an adaptation process, but sending a chat message doesn't itself do that. The application can send a different input, and the same function can return a different output.

```mermaid
flowchart LR
    subgraph T[Training]
      E[Examples] --> A[Parameter adjustment]
      A --> W[Updated parameters]
    end
    subgraph I[Inference]
      X[Input and context] --> F[Model computation]
      P[Fixed parameters] --> F
      F --> Y[Prediction]
    end
```

*Figure 2.1 — Training adjusts the numbers that define the model. During ordinary inference, the input enters the computation while the learned parameters stay fixed.*

A **prediction** is the model's output for the task. It might be a spam label, a score or a distribution over possible next tokens. The output depends on both the input and the parameters. A chat message changes the input, not the learned parameters. That helps explain how a model can use a new example in a prompt without being retrained on it. It doesn't mean the example has become permanent memory.

## 2.2 Turning information into numbers

A temperature reading such as 21 is one number. In this setting we call it a **scalar**. Put three readings in order, $$[21,22,19]$$, and we have a **vector**. Put the readings for two rooms in a table with one row per room and one column per time, and we have a **matrix**. Stack one such table per day and we have a three-axis array.

A **tensor** is the general array term used in deep learning. Scalars, vectors and matrices are tensors with zero, one and two axes respectively. An **axis** is a direction in the array along which we index values. Its size tells us how many positions it has. The **shape** lists the axis sizes in order. [Goodfellow et al., Chapter 2](https://www.deeplearningbook.org/contents/linear_algebra.html) develops this array vocabulary.

![A scalar, a three-element vector, a two-by-three matrix and three two-by-three tables with their shapes](/assets/img/books/llm-engineering/ml-foundations/array-shapes.svg)

*Figure 2.2 — Worked shapes. Each extra axis adds a way to index the values. The last example has three tables, each with two rows and three columns.*

For the room table, shape $$(2,3)$$ means two rows and three columns. Shape $$(3,2)$$ contains the same number of values but organizes them differently. A model expecting one layout can receive the wrong information even when the total number of values matches.

Text also needs a numerical representation. A tokenizer divides text into pieces called **tokens**. A token can be a word, part of a word or another piece of text. Each token has an identifier in the tokenizer's vocabulary. A token ID is an index, not a meaning. ID 3 isn't necessarily closer in meaning to ID 4 than to ID 20.

A model can look up a vector associated with an ID in an **embedding table**. Here's a tiny illustrative table. These numbers aren't taken from a trained model.

| Token ID | Token | Embedding row |
|---:|---|---|
| 0 | the | [0.2, 0.1, 0.0, 0.3] |
| 1 | Moon | [0.8, 0.4, 0.1, 0.2] |
| 2 | Earth | [0.7, 0.5, 0.2, 0.1] |
| 3 | orbits | [0.1, 0.6, 0.3, 0.4] |
| 4 | . | [0.0, 0.1, 0.2, 0.1] |

Suppose the input IDs are $$[0,1,3]$$. Looking up those rows gives three vectors, each with four numbers. The result has shape $$(3,4)$$. The first axis is the token position and the second is the embedding dimension. We haven't yet changed each vector based on the surrounding words. Later model layers can do that.

If we process two sequences of three tokens together, the IDs can have shape $$(2,3)$$ and the embeddings $$(2,3,4)$$. The first axis is the **batch** of sequences, the second is position within a sequence and the third is the vector's features. Real sequences may have different lengths and need additional handling. When you see a shape, ask what each axis means before assuming what the numbers represent.

## 2.3 The math behind LLMs

Before multiplying rows and columns, try two simpler operations on the temperature
readings. Suppose two rooms have readings $$[21,22]$$ and $$[19,20]$$ at the same
two times. Adding the vectors gives $$[21+19,22+20]=[40,42]$$. Each position
combines readings from the same time. This is **vector addition**. The sums
aren't room temperatures, but they show how corresponding entries combine.

Now multiply the first vector by 2. The result is $$[42,44]$$. This is
**scalar multiplication**. The same number scales every entry. In a model,
scaling a vector changes its length without changing its direction when the
scale is positive. Adding vectors can change both.

Suppose a course gives an assignment a weight of 0.4 and an exam a weight of 0.6. A student scores 80 and 90. The final grade is $$0.4\times80+0.6\times90=86$$. We multiplied corresponding values and added the results. This operation is a **dot product**.

For two vectors of equal length, $$x$$ and $$y$$, multiply each pair of corresponding entries and add them. If $$x_i$$ means entry $$i$$ of $$x$$, then

$$
x \cdot y = \sum_i x_i y_i.
$$

The symbol $$\sum$$ means “add these terms.” For $$x=[2,1]$$ and $$y=[1,3]$$, the result is $$2(1)+1(3)=5$$. The dot product can also describe how two arrows align. Its value depends on their lengths as well as their directions. We'll return to that distinction when we compare representations.

A matrix can hold several rows of weights. Let $$W$$ contain two rows and two columns, and write the input $$x$$ as a column:

$$
W = \begin{bmatrix}2 & -1\\0 & 3\end{bmatrix},\qquad
x = \begin{bmatrix}1\\2\end{bmatrix}.
$$

Each row produces one dot product with the input. Matrix-vector multiplication gives

$$
Wx = \begin{bmatrix}2(1)-1(2)\\0(1)+3(2)\end{bmatrix}
= \begin{bmatrix}0\\6\end{bmatrix}.
$$

The two outputs are different combinations of the same inputs. If $$W$$ has shape $$(m,n)$$, the input column must have $$n$$ entries and the output has $$m$$. The inner sizes have to agree.

The matrix doesn't have to be square. Try two rows of three weights with a
three-element input:

$$
W=\begin{bmatrix}2&-1&1\\0&3&-2\end{bmatrix},\qquad
x=\begin{bmatrix}1\\2\\4\end{bmatrix}.
$$

Each row still produces one number:

$$
Wx=\begin{bmatrix}2(1)-1(2)+1(4)\\0(1)+3(2)-2(4)\end{bmatrix}
=\begin{bmatrix}4\\-2\end{bmatrix}.
$$

There are two outputs because there are two rows. Each row has three entries
because the input has three entries. A $$2	imes3$$ matrix times a $$3	imes1$$
column gives a $$2	imes1$$ column.

Return to the first, two-by-two $$W$$. Put a second input beside its original input. Each column of $$X$$ is an input vector:

$$
X = \begin{bmatrix}1 & 0\\2 & 1\end{bmatrix},\qquad
WX = \begin{bmatrix}
2(1)-1(2) & 2(0)-1(1)\\
0(1)+3(2) & 0(0)+3(1)
\end{bmatrix}
= \begin{bmatrix}0 & -1\\6 & 3\end{bmatrix}.
$$

That's matrix-matrix multiplication. Each output cell is the dot product of a row of $$W$$ and a column of $$X$$, as in [Goodfellow et al., Section 2.2](https://www.deeplearningbook.org/contents/linear_algebra.html). If the shapes are $$(m,n)$$ and $$(n,k)$$, the result is $$(m,k)$$. In this example the first column of the result is the earlier matrix-vector result.

![Highlighted first row of W and first column of X produce the top-left output cell, zero](/assets/img/books/llm-engineering/ml-foundations/matrix-product.svg)

*Figure 2.3 — Worked matrix product. The highlighted row and column produce the top-left cell. The remaining cells use the same rule with different rows and columns.*

You'll also see a superscript $$\mathsf{T}$$ for **transpose**. It swaps rows and columns: a matrix of shape $$(m,n)$$ becomes one of shape $$(n,m)$$. The entries don't change, but their positions do. Some code stores a batch as rows rather than columns, so check the convention before multiplying. Chapter 3 uses transposes when it builds matrices of attention scores.

## 2.4 How neural networks work

Take one of those rows of weights and add a number before deciding what to pass on. For inputs $$x_1$$ and $$x_2$$, weights $$w_1$$ and $$w_2$$, and bias $$b$$, the weighted sum is

$$
z = w_1x_1+w_2x_2+b.
$$

A **weight** controls how much an input contributes to this sum. The **bias** shifts the sum even when the inputs are zero. An artificial **neuron** can apply an activation function to the sum.
That function decides what value to pass on. [Goodfellow et al., Chapter 6](https://www.deeplearningbook.org/contents/mlp.html)
describes this feedforward computation.

One example is ReLU, short for rectified linear unit. It returns zero for a negative input and leaves a positive
input unchanged. Let $$t$$ be an input and $$z=t+1$$ its sum after adding one.
This straight-line function is an affine function, a linear transformation
plus a constant. As $$t$$ moves from $$-3$$ to $$-1$$
to $$2$$, the sum moves from $$-2$$ to $$0$$ to $$3$$. After ReLU, the values are
$$0$$, $$0$$ and $$3$$. For inputs below minus one, the output stays at zero. The output no
longer follows one straight line across the whole range.

![The affine line z equals t plus one and its ReLU output, flat below t equals minus one](/assets/img/books/llm-engineering/ml-foundations/affine-relu.svg)

*Figure 2.4 — Worked comparison. ReLU clips the negative part of the affine sum to zero. The bend at the point where the sum reaches zero makes the result nonlinear.*

We can write ReLU as $$\operatorname{ReLU}(z)=\max(0,z)$$, where $$z$$ is
the sum before activation. The maximum picks the larger of zero and $$z$$.

Why not just stack more weighted sums? Without an activation between them,
two affine layers can be combined into one. Here the constant is the bias. For two layers,

$$
W_2(W_1x+b_1)+b_2=(W_2W_1)x+(W_2b_1+b_2).
$$

The matrices combine into one matrix and the biases into one bias. The
nonlinear bend prevents this particular simplification in general. This is a
statement about the functions these layers can represent under the stated
assumptions, not a claim that every deeper system has identical costs or that
every neural-network component is an affine layer.

A **layer** can compute several weighted sums at once. Let's follow a tiny network with two inputs, two hidden units and one output. The numbers are illustrative fixed weights, not the result of training. Use column vectors for the inputs and hidden values:

$$
x=\begin{bmatrix}1\\2\end{bmatrix},\quad
W_1=\begin{bmatrix}1&-1\\1&1\end{bmatrix},\quad
b_1=\begin{bmatrix}0\\1\end{bmatrix}.
$$

First compute the hidden values before activation:

$$
W_1x+b_1 =
\begin{bmatrix}1(1)-1(2)+0\\1(1)+1(2)+1\end{bmatrix}
=\begin{bmatrix}-1\\4\end{bmatrix}.
$$

Apply ReLU to each entry. The first becomes zero and the second stays four, so $$h=[0,4]^{\mathsf{T}}$$. The superscript indicates we're writing the list as a column. The output layer uses weights $$[2,3]$$ and bias 1:

$$
y=2(0)+3(4)+1=13.
$$

![Two inputs feed two ReLU units with values zero and four, then an output with value thirteen](/assets/img/books/llm-engineering/ml-foundations/forward-pass.svg)

*Figure 2.5 — Worked forward pass. The first hidden unit's negative sum becomes zero. The output combines the two activated values.*

A **forward pass** runs this computation from input to output. The hidden layer is called hidden because its values are internal to the network. A network's depth refers to its sequence of layers. Nonlinearities let a stack represent functions that a single affine transformation cannot. Real LLMs have additional operations and connections; Chapter 3 explains how those pieces fit together.

How many parameters does this toy network have? The first matrix has four weights and its bias has two entries. The output layer has two weights and one bias. That's $$4+2+2+1=9$$ learned numbers. For a dense layer with $$n_{\mathrm{in}}$$ inputs and $$n_{\mathrm{out}}$$ outputs, the count is $$n_{\mathrm{in}}n_{\mathrm{out}}+n_{\mathrm{out}}$$ when there is one bias per output. An embedding table with $$V$$ rows and $$D$$ columns has $$VD$$ entries if all are learned independently.

A model described as 7B has roughly seven billion parameters under the naming convention used for that model. Counts can include embeddings, normalization parameters and other learned tensors, not just dense-layer weights. Tied weights may be shared rather than counted twice. The count alone doesn't tell you how accurate or reliable the model will be.

## 2.5 How models represent information

A map uses coordinates to locate a city. The coordinates aren't the city, and two maps can use different coordinate systems. An **embedding** is a learned vector representation of an item. It's useful because of the relationships it helps the model compute, not because it gives a dictionary definition. Early language-model research explored learning word representations together with a model of word sequences [Bengio et al.](https://www.jmlr.org/papers/v3/bengio03a.html).

For a familiar illustration, imagine a model that represents “doctor” as
$$[1,0]$$, “physician” as $$[0.9,0.1]$$ and “bicycle” as $$[0,1]$$. These
invented two-number vectors aren't measurements from a model. The first two
words can appear in similar contexts, and their vectors point in similar
directions in this example. Real learned vectors may capture useful
relationships of this kind, but the result depends on the model and its
training. A coordinate doesn't independently mean “medical” or “vehicle.”

A **vector space** gives us a way to combine vectors and compare their positions or directions. In a learned space, related items may have nearby or aligned representations. Whether that relationship helps depends on what the model learned and what we're asking. The word “bank” can be related to a river or to money. A representation that includes surrounding words can differ from a fixed lookup row for the token.

We already know how to compute a dot product. To compare directions without letting length dominate, divide by the lengths of both vectors. The length of $$x=[x_1,x_2]$$ is $$\|x\|=\sqrt{x_1^2+x_2^2}$$. For nonzero vectors, **cosine similarity** is

$$
\operatorname{cos}(x,y)=\frac{x\cdot y}{\|x\|\|y\|}.
$$

Take $$a=[1,0]$$, $$b=[2,0]$$ and $$c=[1,1]$$. The dot product of $$a$$ and $$b$$ is 2. Their lengths are 1 and 2, so the cosine is $$2/(1\cdot2)=1$$. For $$a$$ and $$c$$, the dot product is 1 and the lengths are 1 and $$\sqrt{2}$$. The cosine is $$1/\sqrt{2}\approx0.71$$. The longer horizontal arrow points in exactly the same direction as the shorter one.

![Two horizontal vectors of different lengths and a diagonal vector, with their dot products and cosine similarities](/assets/img/books/llm-engineering/ml-foundations/vector-similarity.svg)

*Figure 2.6 — Worked comparison. Scaling a vector by a positive factor changes its dot product with another vector but leaves their cosine similarity unchanged.*

Cosine similarity is undefined if either vector has zero length. It measures direction, not truth. Two sentences can be close in a representation while disagreeing about a fact. And a single embedding dimension usually isn't a reliable label such as “sentiment” or “royalty.” Relationships can be spread across many entries. Chapter 12 develops the search use of embeddings.

## 2.6 Learning versus memorizing

A student can memorize the answers to a practice sheet and score perfectly when the same sheet appears again. A new problem tells us more about whether the student can use the idea. **Generalization** is the model's ability to perform well on new examples from the relevant setting.

A model can both memorize some training examples and generalize to others. **Overfitting** means it has fitted details of the training data that don't transfer well to the intended new data. **Underfitting** means it hasn't captured enough of the relevant pattern, often showing poor performance even on training examples. A gap between training and held-out performance—performance on examples kept aside during training—is a reason to investigate. It doesn't identify one cause by itself. For instance, [Zhang et al.](https://arxiv.org/abs/1611.03530) showed that the image-classification networks they tested could fit randomly assigned training labels. That result illustrates why fitting a training set alone doesn't establish generalization.

Use separate data for different decisions. The **training set** supplies examples used to adjust parameters. The **validation set** helps choose among development choices, such as which model checkpoint to use. The **test set** is reserved for a final check after those choices. If you repeatedly choose changes based on the test score, the test set starts to act like validation data.

```mermaid
flowchart TD
    D[Collected examples] --> T[Training set]
    D --> V[Validation set]
    D --> E[Test set]
    T --> P[Fit parameters]
    V --> C[Choose a candidate]
    P --> C
    C --> F[Final evaluation]
    E --> F
    E -. Leakage if used to choose changes .-> C
```

*Figure 2.7 — The test set is for the final check. If its answers influence development choices, the final score no longer measures a fully held-out decision.*

**Data leakage** occurs when information that should be held out influences training or development. **Benchmark contamination** is overlap between evaluation material and data the model encountered during training. A public benchmark question and its answer might appear in a pretraining corpus. A high score on that item then tells us less about handling a genuinely new question. It doesn't prove the model lacks the underlying capability. [Deng et al.](https://aclanthology.org/2024.naacl-long.482/) investigate overlap and probing methods, including limitations when the training corpus is unavailable.

For a hosted model, you often cannot establish which documents appeared in pretraining. Record what you can verify about your own splits and what remains unknown. Keep related examples together when splitting if near-duplicates would otherwise cross the boundary. A random split of messages from the same conversation can make the test set easier than a split by conversation.

A **distribution shift** occurs when the inputs or their relationship to the desired outputs differ between settings. Imagine testing a support assistant on short, carefully typed English questions, then receiving long messages in several languages. The test score can be honest and still fail to describe that workload. Check examples from the intended setting before deciding that a model is ready for it. Chapter 5 covers evaluation in more detail.

Here's a worked example of why the mix matters. Suppose a model gets 90% of short questions and 60% of long questions right. In a test of 100 questions with 80 short and 20 long, that gives 72 + 12 = 84 correct. With 20 short and 80 long, it gives 18 + 48 = 66 correct. This illustration assumes the success rate within each group stays fixed. The overall rate changes from 84% to 66% because the mix changes. In a real deployment, the rates within the groups can change too.

## 2.7 How models make predictions

For a next-token prediction, a language model produces a raw score for each
possible vocabulary item. These scores are called **logits**. A logit can be
negative, and the scores don't have to sum to one. A normalization step turns
them into a **probability distribution** with nonnegative values that sum to
one. Chapter 4 explains the conversion and how a token is selected.

The probabilities are **conditional** on the input context and the trained
model. They describe the model's relative likelihood for possible next tokens.
They don't say how likely an entire answer is to be factually correct.

Consider “The capital of Australia is”. In a toy vocabulary, assume each city
name is one token. Suppose the raw scores are 2, 1 and 0. A softmax conversion
gives the following probabilities, rounded to four decimal places. Softmax
turns the scores into positive values and scales them to sum to one. These
are worked numbers, not results from an LLM.

| Next token | Raw score | Probability |
|---|---:|---:|
| Sydney | 2 | 0.6652 |
| Canberra | 1 | 0.2447 |
| Melbourne | 0 | 0.0900 |

The rounded entries sum to 0.9999; before rounding they sum to one. Sydney has
the highest probability under this toy distribution, but Canberra is the
capital. A likely continuation can be factually wrong.

![Worked probability bars: Sydney about 66.5%, Canberra about 24.5%, Melbourne about 9.0%](/assets/img/books/llm-engineering/ml-foundations/next-token-probabilities.svg)

*Figure 2.8 — Worked distribution for the illustrative scores above. The longest bar is the most likely token under this distribution, and it is factually incorrect.*

**Calibration** asks whether stated confidence matches observed correctness over many comparable predictions. Suppose a classifier assigns 0.8 confidence to a set of predictions. If roughly 80% of those predictions are correct, that group is reasonably calibrated. One group doesn't establish calibration everywhere, and a small sample can be misleading. [Guo et al.](https://arxiv.org/abs/1706.04599) studied calibration in image and document classification. Their findings aren't a measurement of every LLM's answer-level confidence.

For generated text, deciding what counts as a correct answer is itself part of the evaluation. A next-token probability isn't the same quantity as the probability that the whole answer is correct. The model might continue a common false statement fluently. Check the answer against the task and evidence rather than treating a likely token as a truth score.

## 2.8 Putting everything together

Return to the Moon follow-up. The application supplies the earlier messages as input. The model represents the text numerically, applies its learned transformations and produces scores for the next token. A generation procedure uses those scores to choose a continuation. The parameters normally stay fixed throughout this inference request. The next chapter opens up the architecture that organizes these transformations.

Keep two questions separate as you read it. What computation produced this output from this input? And what evidence says that output will be useful on new inputs? Shapes and forward passes help answer the first. Held-out data and careful evaluation help answer the second.

The path below separates the values that change with the request from the
learned numbers used in the computation. The output projection turns the final
internal representation into one score per vocabulary item. The diagram
omits other operations that Chapter 3 will introduce. Some models share
weights between the embedding table and output projection.

```mermaid
flowchart TD
    T[Text] --> I[Token IDs]
    I --> E[Embedding vectors]
    E --> N[Neural transformations]
    N --> L[Logits]
    L --> P[Probability distribution]
    A[Learned embedding table] --> E
    B[Learned layer parameters] --> N
    C[Learned output weights] --> L
```

*Figure 2.9 — During ordinary inference, the text and intermediate values change with the request. The learned parameters feed the relevant computations and remain fixed. The final distribution is over the next token, not over the truth of an answer.*

## Check your understanding

Try these before reading the answers. The numbers are worked examples, not measured model results.

1. A second chat message includes the first answer. What changed in ordinary inference: the context, the parameters or both?
2. A batch contains two sequences of five tokens. Each token has a four-number embedding. What is the embedding tensor's shape?
3. Compute the dot product of $$[1,2,3]$$ and $$[0,1,-1]$$. What would happen if you doubled the first vector?
4. Multiply $$\begin{bmatrix}1&2\\3&4\end{bmatrix}$$ by the column $$[1,-1]^{\mathsf{T}}$$. Which entries contribute to the first result?
5. In the network above, replace the input with $$[2,1]^{\mathsf{T}}$$. Compute the hidden values before and after ReLU, then the output.
6. A training score is high and a held-out score is low. Name two things you would check before deciding what caused the gap.
7. A model gives a next token probability of 0.9. Does that establish a 90% chance that the answer is correct?

8. For $$a=[1,0]$$ and $$b=[2,0]$$, compute the dot product and cosine
   similarity. What changes if you replace $$b$$ with $$[0,1]$$?
9. A benchmark question and its answer appear in a model's training corpus.
   What does a correct answer on that item tell you about performance on
   genuinely new questions? What would you check next?

**Answers**

1. The input context changed; ordinary inference didn't update the parameters.
2. The shape is $$(2,5,4)$$: batch, token position, embedding coordinate.
3. The dot product is $$0+2-3=-1$$. Doubling the first vector doubles it to
   $$-2$$.
4. The result is $$[-1,-1]^{\mathsf{T}}$$. The first entry is
   $$1(1)+2(-1)=-1$$.
5. The hidden sums are $$[1,4]^{\mathsf{T}}$$. ReLU leaves them unchanged,
   and the output is $$2(1)+3(4)+1=15$$.
6. Check overlap and split construction, then compare the input distributions
   and inspect errors. Overfitting is one possibility.
7. No. The probability concerns the next token under the model and context,
   not the correctness of the complete answer.
8. The dot product is 2 and the cosine is 1. With the replacement vector,
   the dot product and cosine are both 0: the directions are perpendicular.
9. The correct answer gives weak evidence about new questions because the
   item may have been memorized. Check for overlap in available training
   data and evaluate on independently collected, relevant questions. If the
   training corpus is unavailable, record that uncertainty.

## References

- Goodfellow, Bengio and Courville, *Deep Learning* (2016), [Linear Algebra](https://www.deeplearningbook.org/contents/linear_algebra.html), [Machine Learning Basics](https://www.deeplearningbook.org/contents/ml.html) and [Deep Feedforward Networks](https://www.deeplearningbook.org/contents/mlp.html) — array operations, learning, generalization and feedforward layers.
- Bengio et al. (2003), [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html) — learned word representations in a language model.
- Zhang et al. (2017), [Understanding Deep Learning Requires Rethinking Generalization](https://arxiv.org/abs/1611.03530) — experiments on fitting random labels.
- Guo et al. (2017), [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) — confidence calibration in classification.
- Deng et al. (2024), [Investigating Data Contamination in Modern Benchmarks for Large Language Models](https://aclanthology.org/2024.naacl-long.482/) — benchmark overlap and limits of probing.
