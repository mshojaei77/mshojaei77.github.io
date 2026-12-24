---
layout: book-chapter
lang: en
book_id: llm-engineering
chapter_number: 0
book_order: 0
book_status: published
title: "Introduction: Modern LLM Engineering"
description: "LLM Engineering in Action — Introduction: Modern LLM Engineering"
permalink: /book/intro.html
nav_exclude: true
---

# Introduction: Modern LLM Engineering

## Beyond ChatGPT

Imagine you work at a company where employees can claim expenses. Someone asks your internal chatbot, “Can I claim a taxi home after a late shift?” The chatbot says yes and links to the expense policy. You open the link. The policy allows taxis after midnight, and the employee finished at 10 p.m. The chatbot found a real rule but missed the condition that mattered.

Now imagine you have to fix it. You could ask the model to read the policy more carefully. You could give it the paragraph containing the rule and its exception. You could also check the time in Python if the policy is clear enough to express as a rule. Which change would you try first? How would you know it helped?

Using ChatGPT gives you a feel for asking a model questions. Building a chatbot that other people rely on adds a few decisions like these. You need to decide what information the model gets, how to check its answers and what happens when it gets something wrong. This book starts there.

## What Is LLM Engineering?

A large language model (LLM) takes a sequence of tokens and generates more tokens. A token can be a word, part of a word or punctuation. The model uses the input to predict what comes next. It can write an answer that sounds convincing even when the answer is wrong.

LLM engineering is the work of understanding that behavior and building systems around it. Suppose you are making a study assistant that answers questions about a textbook. You decide how to find the relevant pages, how to pass them to the model and how to check whether the answer is supported by those pages. You also measure how long students wait and how much each answer costs.

Sometimes the right fix is outside the model. If the textbook says the exam is on Tuesday and your code passes an old edition to the model, changing the model may do nothing. First check which edition reached it.

## How LLM Applications Work

Consider a chatbot that answers questions about a collection of thousands of documents. Sending the whole collection with every question would be expensive and may exceed the amount of text the model can accept. Instead, you can search the collection for a few relevant passages and send those passages with the question.

Finding the passages is called retrieval. When the application gives retrieved passages to a model so it can write an answer using them, this approach is called retrieval-augmented generation (RAG). The [original RAG paper](https://arxiv.org/abs/2005.11401) describes one way to combine retrieval with generation. If the search misses the page with the answer, the model may have no way to answer from the documents. You can show the passages beside the answer to help the reader check it.

A chat also needs to keep track of the conversation. If a student asks “What about the second example?”, the model needs to know which example they mean. The application can send earlier messages along with the new question. Choosing which messages and other information to include is part of context engineering.

A tool-using assistant can do more than write text. For example, it might look up a meeting time using a calendar tool. The model requests the lookup, your application checks and runs it, and the result goes back to the model. If the assistant can also cancel meetings, your application needs to check permission before doing so. A model asking to take an action does not grant that permission.

## Why LLM Applications Fail

Return to the expense chatbot. Perhaps the search returned only the general rule. Perhaps it returned the exception too, but the model ignored it. Those failures look similar to the employee. To you, they suggest different fixes.

Inspect the passages sent to the model. Then compare the answer with those passages. You can try the same question with the exception placed beside the rule. Research in [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/) found that the position of relevant information affected performance on the models and tasks studied. That does not tell you what your model will do. It gives you a reason to test the placement yourself.

Other failures are easier to miss. A model may return a well-formed answer with the wrong date, or cite a page that does not support its claim. A tool call may have the right format and the wrong meeting ID. Check the result against what you know to be correct. For a calendar action, verify the meeting and the user's permission before changing anything.

## The LLM Engineering Toolbox

Start with the problem you can see. If the chatbot answers in a format your application cannot read, try a prompt that specifies the format and shows an example. Prompting means writing the instructions and examples you give the model. Check the output in code when the format matters.

If the model has the wrong information, look at its context: the messages, passages and tool results it receives for this answer. You may need to remove an outdated message, retrieve a newer document or put the relevant passage where the model can use it. RAG helps when the information lives in a collection you can search.

If the answer depends on a live value, such as a meeting time, a tool can look it up. An agent is a system in which the model can choose actions and use their results to decide what to do next. Give it only the tools and permissions the task needs. For a fixed sequence of steps, ordinary Python may be easier to check.

If you need to change a model's behavior across many examples, fine-tuning can train it further on a prepared dataset. Before doing that, test whether instructions or better context solve the problem. If the model runs too slowly on your own GPU, inference optimization looks for ways to reduce the time or memory needed to run it. Measure the effect on answer quality as well as speed.

Evaluation tells you whether a change helped. Make a small set of questions with expected answers. Run the current system, record the results, change one thing and run the same questions again. Include questions it used to answer correctly. A fix for one question can break another.

## What You Will Learn

The book has 32 chapters in nine parts. Parts I and II introduce how language models generate text and how to compare their answers. Part III covers instructions, context and reasoning. Part IV shows how to prepare documents for search, retrieve passages and check whether answers use them.

Part V builds on tool use to study agents, their state and memory. Part VI looks at how models run and how to serve requests efficiently. Part VII covers training and adapting models. Part VIII introduces image and audio models. Part IX brings the pieces together through reliability, security and system design.

There are nine cumulative laboratories. You start with a small chat loop, then build a test set, improve prompts, work with a document collection and give an assistant a tool. Later labs examine serving, adaptation and multimodal inputs. The final lab asks you to compare approaches and explain your choice using results.

## How This Book Works

Each chapter starts with a question or a problem you can investigate. When a diagram, a little math or a short Python example helps explain the mechanism, we'll use it. You can read the main explanation first and return to sections marked optional depth when you need the detail.

In an experiment, keep a record of the starting setup. Write down what you expect to change, run the test and compare the result. If the result surprises you, check the inputs and try a smaller example. Keep the model version and settings with your notes so you can repeat the test.

You can begin with basic Python. You don't need a GPU to follow every explanation, though some labs require more memory or compute to run. Check the hardware notes before starting those labs.

## Getting Started

Open Chapter 1 and try the first model interaction. Ask the same question twice, then change one detail and compare the answers. In the chat loop, notice what happens when you send only the latest message and when you also send the conversation history.

Keep one example where the answer surprised you. What did you send? What came back? What would you change to test your explanation? Those are the questions you'll keep asking as the systems get larger.
