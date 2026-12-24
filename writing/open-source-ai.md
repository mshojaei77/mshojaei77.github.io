---
layout: article
lang: en
title: "What Makes an AI Model Open Source? A Practical Guide"
description: "A practical guide to open-source AI: compare weights, training code, data information, and license terms using OSI’s definition."
permalink: /writing/open-source-ai/
nav_exclude: true
date: "2026-11-26T00:00:00Z"
article_kind: essay
show_article_header: false
image: /assets/img/social-card.png
feed:
  excerpt_only: true
last_modified_at: 2026-11-27 00:00:00 +0000
published_article: true
seo:
  type: BlogPosting
---
<h1>What Makes an AI Model Open Source?</h1>

<p>People use “open” to describe model weights, code, datasets, APIs, and products. Those are different kinds of access. A downloadable checkpoint may be useful for local inference or fine-tuning, but weights alone do not answer whether a system meets an open-source definition.</p>

<p>This guide uses the Open Source Initiative’s Open Source AI Definition (OSAID) 1.0 as a specific reference point. The definition applies the freedoms to use, study, modify, and share an AI system, and asks whether people can access the preferred form for making modifications. The name of a model or its repository label is not enough; inspect the artifacts and terms that accompany the exact version.</p>

<h2>Start with the four freedoms</h2>

<p>OSI’s definition asks whether people can:</p>
<ul>
  <li><strong>Use</strong> the system for any purpose without asking permission.</li>
  <li><strong>Study</strong> how it works and how its results were created.</li>
  <li><strong>Modify</strong> it, including to change its behavior or outputs.</li>
  <li><strong>Share</strong> the system, with or without changes, for any purpose.</li>
</ul>

<p>For machine-learning systems, exercising those freedoms requires more than a user-facing application or an inference endpoint. The definition names three central parts of the preferred form for modification: detailed information about training data, the code used to prepare data and build and run the system, and model parameters such as weights. The relevant code includes training and inference code, data processing and filtering, architecture, and supporting settings.</p>

<h2>Inspect each artifact separately</h2>

<table>
  <thead><tr><th>Artifact</th><th>What to check</th></tr></thead>
  <tbody>
    <tr><td>Parameters</td><td>Are the weights and related settings available under terms that allow use, study, modification, and sharing?</td></tr>
    <tr><td>Code</td><td>Can you inspect and change the code needed to process data, train the model, validate it, and run inference? Is that code under an OSI-approved license?</td></tr>
    <tr><td>Data information</td><td>Can a skilled person understand the sources, collection, processing, and characteristics of the training data, and build a substantially equivalent system?</td></tr>
    <tr><td>Terms for the whole release</td><td>Do the terms for the components and their combination preserve the freedoms to use, study, modify, and share?</td></tr>
  </tbody>
</table>

<p>OSAID 1.0 does not require every raw training record to be republished. Its FAQ distinguishes data that can be shared, data that is public or obtainable elsewhere, and data that cannot be shared for reasons such as privacy or other legal constraints. For every category, the data information must describe the data's scope and characteristics, where and how it was obtained, how it was selected and processed, any labeling procedures, and what filtering was applied, with enough detail for a skilled person to build a substantially equivalent system. A source and access route are parts of that record, not a substitute for it. For unshareable data, the description must explain relevant characteristics without exposing the records themselves. A model card or short dataset summary by itself may not provide the information the definition calls for.</p>

<h2>Open weights are not the whole test</h2>

<p>“Open weights” describes access to learned parameters. OSAID applies the same preferred-form requirements when a release is described as an open-source model or open-source weights: the code and data information used to derive the parameters matter too. A checkpoint can still be useful while falling short of that definition.</p>

<p>Check the terms for weights and code independently. A repository can expose files while its terms limit who may use them or for which purposes. The Open Source Definition for software does not permit discrimination against people, groups, or fields of endeavor. Terms that add such restrictions should not be treated as equivalent to an OSI-approved open-source software license.</p>

<p>Training-data rights need their own review. A dataset’s availability does not automatically settle the rights to use, redistribute, or adapt its contents. Creative Commons provides guidance for applying CC license conditions to AI training; the relevant obligations depend on the license and the activity. Record what applies to each artifact instead of assuming one label covers the entire system.</p>

<h2>Openness enables inspection; it does not certify quality</h2>

<p>Access to code, parameters, and data information can make independent inspection and adaptation possible. It does not guarantee that a model is accurate, secure, unbiased, suitable for a particular task, or cheap to operate. Those questions need their own evaluations, with representative data and the deployment conditions you care about.</p>

<p>Likewise, openness is not a single performance level. A release can provide extensive training details and still have limited capability; another can have useful weights while withholding the preferred form for modification. Keep the questions distinct: what may users do, what can they inspect, and how well does the system perform for this application?</p>

<h2>A practical review checklist</h2>

<ol>
  <li>Identify the exact model version and the files included in that release.</li>
  <li>Read the terms for parameters, source code, and datasets separately. Check both modification and redistribution.</li>
  <li>Find the data information: sources, collection and filtering methods, known exclusions, and access conditions.</li>
  <li>Check whether training, validation, and inference code plus relevant configurations are available in a modifiable form.</li>
  <li>Evaluate capability, safety, privacy, latency, and operating cost separately for your intended use.</li>
  <li>Record the version and terms you reviewed; recheck them when the model or hosted offering changes.</li>
</ol>

<p>The goal is a precise description, not a badge: “weights are downloadable under these terms” is a different claim from “this release meets OSAID 1.0.” State which claim your evidence supports.</p>

<h2>Further reading</h2>
<ul>
  <li><a href="https://opensource.org/ai/open-source-ai-definition">Open Source AI Definition 1.0</a> — OSI’s definition and required components for machine-learning systems.</li>
  <li><a href="https://opensource.org/ai/faq">OSAID FAQs</a> — how the definition treats data that cannot be redistributed and what data information should cover.</li>
  <li><a href="https://opensource.org/osd">The Open Source Definition</a> — the criteria for open-source software licenses.</li>
  <li><a href="https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/">Creative Commons: Using CC-Licensed Works for AI Training</a> — guidance on license conditions for training-data use.</li>
</ul>
