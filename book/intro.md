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

## Why This Book?

You are studying for an exam. The lecture notes make sense until you reach a page that seems to skip three steps. You ask ChatGPT to explain it in simpler words. The explanation helps. Then you ask about the missing step, and the assistant gives you an answer that sounds convincing. You check the notes again and find that it has misunderstood the example.

Perhaps you upload the notes as a PDF and ask for a summary. Now the answer mentions a point you remember from class, but leaves out the exception written underneath it. Or you ask a second assistant the same question and get a different answer. Which one should you trust?

Experiences like these make it natural to wonder what happens between asking a question and seeing an answer. Why can an assistant explain a difficult idea one moment and miss a simple detail the next? Why does it sometimes forget what you told it earlier? And why do some assistants respond almost immediately while others take longer?

This book is for readers who want to explore those questions and eventually build systems of their own. Your experience using an AI assistant is enough to start.

## What Is This Book About?

LLM Engineering in Action is a practical introduction to engineering with large language models, often called LLMs. These are models used in applications that work with language, such as the assistants you may already know. The book follows the path from understanding their behavior to building and studying systems that use them.

Think about an assistant that helps students find information in their course materials. You might want it to answer questions about a lecture, compare two explanations or point to the page where a definition appears. Someone has to decide how well it should answer, what information it may use and how to tell when it is wrong. Those are some of the questions an LLM engineer works on.

The focus is language models and the systems built around them. It is not a general programming textbook, a guide to building websites or a course on cloud administration. Code appears when it helps us understand a model or a technique. You will also find that some problems are better solved without a language model at all.

## Questions We Will Explore

Imagine photographing a handwritten math problem and asking an assistant for help. Does it read the handwriting correctly? Does it solve the problem, or does it produce an explanation for a different question? When you return to the conversation later, does it still know which problem you mean?

Or imagine asking an assistant to answer questions about a long PDF. How does it find the page that matters? What happens when two pages seem to disagree? How could you tell whether an answer really comes from the document?

We will also ask why two models give different answers, how to compare them fairly and when a smaller model might be enough. What changes when you run a model on your own computer? What if you want an assistant to do more than answer questions?

These questions lead to topics you may hear called retrieval, agents, fine-tuning and inference. There is no need to memorize those names now. We will meet each topic where there is a reason to study it and build on what you have already learned.

## Who Should Read This Book?

The book is written for curious students and beginning AI engineers who want to understand more than the chat window. You might have used an assistant to summarize lecture notes, explain a reading or help with code. Perhaps you wonder how people build these tools.

You do not need professional AI experience. If some terms in this preface are new to you, that is fine. The early chapters are there to help you get started. Readers with more experience can use the questions and chapter descriptions to find the parts they want to explore.

## What You Need to Know

A little Python will help when you reach the examples. If you have written a loop, called a function or worked with a list, you have a useful starting point. If your programming experience is limited, take the code slowly and use the explanations alongside it. You do not need to have built an AI application before.

Some later topics use mathematics, including ideas from linear algebra and probability. The book introduces the ideas needed for the discussion as they become relevant. You do not need a powerful computer to read the explanations. Some practical labs need more computing resources, and their hardware notes will help you decide what you can run.

## How This Book Teaches

The chapters connect ideas to questions you can recognize. Examples, diagrams and small pieces of code help explain what is happening. When a mathematical idea matters, the discussion gives you time to follow the notation and see what it means.

The book also asks you to look at results carefully. An answer that reads well may still be wrong, and a change that helps with one question may not help with another. As you learn, you will become better at asking what a result actually shows. More complicated techniques will not always be the best choice.

## Your Learning Journey

The curriculum spans 32 numbered chapters in nine parts, with some chapters still in preparation. Parts I and II introduce the foundations of language models and the questions behind comparing their answers. Part III turns to instructions, context and reasoning. Part IV explores how models can use information from documents and how to tell whether an answer is grounded in those documents.

Part V looks at assistants that use tools and carry information across steps. Part VI focuses on running models and serving requests efficiently. Part VII explores how models can be trained and adapted. Part VIII brings images and audio into the picture. Part IX brings the earlier ideas together through questions about reliability, security and system design.

Nine planned practical laboratories connect the topics. You will begin with a small chat application and return to it as your understanding grows. Later labs involve comparing answers, working with documents and tools, studying model performance and exploring images or audio. The final lab brings several approaches together in a technical comparison. The labs give you a place to try ideas from the chapters and see what you still want to understand.

## Before We Begin

You can read the book in order, especially if language models are new to you. Each part builds on ideas introduced earlier. If you jump to a topic that interests you, look back when a term or example feels unfamiliar. Take the time you need to understand each step.

Think of a conversation with an AI assistant that made you curious. Perhaps it explained a difficult lesson well. Perhaps it gave you an answer you later discovered was wrong. Keep that question in mind as you read. Chapter 1 begins the journey from familiar conversations toward understanding the models behind them.
