# AMBEL: Understanding the Capabilities of Large Language Models for Evidence-Grounded Android Malware Behavior Analysis

AMBEL evaluates how well large language models (LLMs) understand Android application behavior, identify key evidence, reason from that evidence, and make security judgments. This repository provides the core implementation of AMBEL and a set of example Behavior Context Units (BCUs). 

## `AMBEL/`

The code controls which evidence is visible to each model and how it is organized. It supports five LLMs, each of which analyzes individual BCUs and then combines its own reports into an application-level assessment.

## `data/`

This folder contains selected, redacted BCUs from one Android application. The sample illustrates the input format for network-associated (`result_n/`), component-associated (`result_c/`), and statically-supported (`result_s/`) BCUs.
