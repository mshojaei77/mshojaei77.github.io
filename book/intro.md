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

## What this book is about

Using an LLM is easy enough. You open ChatGPT, write a question and get an answer. Building something with an LLM gets interesting when the answer looks right but isn't, or when the same setup works well for one task and struggles with another.

That's the part of AI engineering this book focuses on. We'll look at what's happening inside a language model, how to measure what it can do, and how to build systems that use it well. We'll also look at what it takes to run a model efficiently and what changes when we train or adapt one.

There's quite a bit between sending a prompt and getting a useful system. Some of it is about the model. Some of it is about the information it receives, the tools it can use and the way we check its work. The book follows those questions from the fundamentals to the more demanding parts of LLM engineering.

## What we'll cover

We start with language models themselves. How do they represent text? What happens when they generate a response? Why can two runs of the same prompt give different answers? These are useful questions even if you've already built a few applications with a model API.

Then we'll get into evaluation and model selection. A model can do well on a benchmark and still miss the details that matter for your task. We'll look at how to compare models and investigate their errors before moving on to prompting, context engineering and reasoning.

Retrieval is another part of the picture. We'll study how to find relevant material in a collection of documents and how to tell whether an answer is supported by it. From there, we'll move to tool use and agents, including what happens when an agent needs to keep track of work across several steps.

The later parts go deeper into running and changing models. We'll cover inference and serving, training and adaptation, and models that work with images and audio. Reliability and security run through the book, and the final part brings those concerns together with the decisions involved in designing an LLM system.

The focus stays on LLM engineering. You'll see Python and other implementation details when they help explain a model or a technique. This isn't a general software engineering course, a web development tutorial or a guide to managing cloud infrastructure.

## Who is it for?

If you've used an AI assistant and want to understand how these systems work, you can start here. You don't need experience building models. A little Python will help with the code examples. If you're new to the math, take the time to work through the explanations when it comes up.

If you've already built LLM applications, some of the early material may be familiar. The later chapters go into questions that are easy to miss when you're working through a quick demo, from memory use to how we evaluate a tool-using system.

## How to read the book

The curriculum has 32 numbered chapters in nine parts. It moves from model fundamentals and evaluation to prompting, retrieval and agents, then to inference, training and multimodal models. The final part covers reliability, security and system design. Some chapters are still in preparation.

The nine planned laboratories connect the topics through practical work. They start small and build toward comparisons of different approaches. You'll have room to try things out, keep the results and revisit earlier decisions as you learn more.

Reading in order is a good starting point. If you jump ahead, check the prerequisites when an idea feels unfamiliar. Chapter 1 begins with experimenting with language models. That's where we'll start.
