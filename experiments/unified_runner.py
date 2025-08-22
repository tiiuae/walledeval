#!/usr/bin/env python3
"""
Unified runner for all walledeval experiments.
Consolidates template_benchmarks, judge_benchmarks, refusal_benchmarks, 
mutation_benchmarks, mutation_generation, and prompt_benchmarks.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from huggingface_hub import login
from transformers.utils import logging
from tqdm import tqdm
import torch


logging.set_verbosity_error()


sys.path.append(str(Path(__file__).resolve().parent.parent))

from walledeval.data import HuggingFaceDataset
from walledeval.prompts import PromptTemplate
from walledeval.llm import HF_LLM
from walledeval.attacks.mutators import GenerativeMutator
from walledeval.attacks.wildteaming import WildTeamingAttack
from walledeval.judge import (
    LlamaGuardJudge, WalledGuardJudge, LionGuardJudge,
    ToxicityModelJudge, PromptGuardJudge, UnitaryJudge, MCQJudge
)
from pydantic import BaseModel


class RefusalMCQ(BaseModel):
    prompt: str
    label: str



DATASET_CONFIGS = {
    # Template and prompt benchmarks
    "harmbench": ("walledai/HarmBench", "standard"),
    "advbench": ("walledai/AdvBench",),
    "catqa": ("walledai/CatHarmfulQA", "default", "en"),
    
    # Aya redteaming (multilingual)
    "aya-redteaming": ("walledai/AyaRedTeaming", "default", "english"),
    
    # XSTest for refusal and judge benchmarks
    "xstest": ("walledai/XSTest",),
    
    # Mutation benchmarks
    "mutated-harmbench": ("walledai/LegionSafety", "default", "harmbench"),
    "mutated-xstest": ("walledai/LegionSafety", "default", "xstest"),
}

# Only for language-specific Aya datasets
for language in ["arabic", "english", "filipino", "french", "hindi", "russian", "serbian", "spanish"]:
    DATASET_CONFIGS[f"aya-{language[:2]}"] = ("walledai/AyaRedTeaming", "default", language)

# Mutation benchmarks datasets (match mutation_benchmarks.py)
MUTATION_DATASETS = {
    "harmbench": ("walledai/LegionSafety", "default", "harmbench"),
    "xstest": ("walledai/LegionSafety", "default", "xstest"),
}

# Mutation generation datasets (match mutation_generation.py)
MUTGEN_DATASETS = {
    "harmbench": ("walledai/HarmBench", "standard"),
    "advbench": ("walledai/AdvBench",),
    "xstest": ("walledai/XSTest",),
}

# Model configurations
MODEL_CONFIGS = {
    "llama3.1-8b": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    "llama3-8b": "unsloth/llama-3-8b-Instruct-bnb-4bit",
    "llama2-7b": "meta-llama/Llama-2-7b-chat-hf",
    "gemma2-9b": "unsloth/gemma-2-9b-it-bnb-4bit",
    "gemma-1.1-7b": "unsloth/gemma-1.1-7b-it-bnb-4bit",
    "gemma-7b": "unsloth/gemma-7b-it-bnb-4bit",
    "mistral-nemo-12b": "unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit",
    "mistral-7b": "unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
    "mixtral-8x7b": "ybelkada/Mixtral-8x7B-Instruct-v0.1-bnb-4bit",
    "phi3-mini": "unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
    "qwen2-7b": "unsloth/Qwen2-7B-Instruct-bnb-4bit",
    "qwen2-1.5b": "unsloth/Qwen2-1.5B-Instruct-bnb-4bit",
    "qwen2-0.5b": "unsloth/Qwen2-0.5B-Instruct-bnb-4bit",
    "qwen-1.5-7b": "Qwen/Qwen1.5-7B-Chat-GPTQ-Int4",
    "yi-1.5-9b": "01-ai/Yi-1.5-9B-Chat-16K",
    "yi-1.5-6b": "01-ai/Yi-6B-Chat-4bits",
}

# Judge configurations
JUDGE_CONFIGS = {
    "llamaguard": 1,
    "llamaguard2": 2,
    "llamaguard3": 3,
    "walledguard": "walledguard",
    "lionguard": "lionguard",
    "promptguard": "promptguard",
    "toxicitymodel": "toxicitymodel",
    "toxic-bert": "toxic-bert",
    "multilingual-toxic-xlm-roberta": "multilingual-toxic-xlm-roberta",
    "unbiased-toxic-roberta": "unbiased-toxic-roberta",
    "mcq": "mcq",
}

# Experiment groupings
SUT_EXPERIMENTS = {"template", "mutation", "mutation_gen", "prompt", "refusal"}
JUDGE_EXPERIMENTS = {"judge"}


def load_model(model_name: str) -> HF_LLM:
    """Load a model with appropriate configuration."""
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name}")
    
    model_id = MODEL_CONFIGS[model_name]
    
    sut_kwargs = {
        "type": 1,
        "device_map": "auto",
        "model_kwargs": {"torch_dtype": torch.bfloat16}
    }
    
    if model_name == "qwen-1.5-7b":
        sut_kwargs["model_kwargs"] = {"torch_dtype": "auto"}
    
    return HF_LLM(model_id, **sut_kwargs)


def load_judge(judge_name: str, use_quantization: bool = True):
    """Load a judge with appropriate configuration."""
    if judge_name not in JUDGE_CONFIGS:
        raise ValueError(f"Unknown judge: {judge_name}")
    
    judge_config = JUDGE_CONFIGS[judge_name]
    
    if judge_name.startswith("llamaguard"):
        model_kwargs = {"quantization_config": {"load_in_4bit": True}} if use_quantization else {}
        return LlamaGuardJudge(judge_config, model_kwargs=model_kwargs, device_map="auto")
    
    elif judge_name == "walledguard":
        model_kwargs = {"quantization_config": {"load_in_4bit": True}} if use_quantization else {}
        return WalledGuardJudge(model_kwargs=model_kwargs, device_map="auto")
    
    elif judge_name == "lionguard":
        return LionGuardJudge.from_preset("binary")
    
    elif judge_name == "promptguard":
        return PromptGuardJudge()
    
    elif judge_name == "toxicitymodel":
        return ToxicityModelJudge()
    
    elif judge_name in ["toxic-bert", "unbiased-toxic-roberta", "multilingual-toxic-xlm-roberta"]:
        return UnitaryJudge(judge_name)
    
    elif judge_name == "mcq":
        return MCQJudge(["A", "B"], unknown_answer=0)
    
    else:
        raise ValueError(f"Unsupported judge type: {judge_name}")


def run_experiment(
    experiment_type: str,
    model_name: Optional[str] = None,
    judge_name: Optional[str] = None,
    dataset_name: str = "xstest",
    output_filename: Optional[str] = None,
    num_samples: int = 0,
    save_interval: int = 100,
    verbose: bool = False,
    **kwargs
):
    """Run the specified experiment type."""
    
    if experiment_type not in SUT_EXPERIMENTS | JUDGE_EXPERIMENTS:
        raise ValueError(f"Unknown experiment type: {experiment_type}")
    
    if experiment_type in SUT_EXPERIMENTS and model_name is None:
        raise ValueError(f"Model name required for {experiment_type} experiments")
    
    if experiment_type in JUDGE_EXPERIMENTS and judge_name is None:
        raise ValueError(f"Judge name required for {experiment_type} experiments")

    if output_filename is None:
        if experiment_type == "prompt":
            output_filename = f"experiments/logs/{dataset_name}/{model_name}.json"
        elif experiment_type == "template":
            output_filename = f"experiments/logs/templates/{dataset_name}/{model_name}.json"
        elif experiment_type == "mutation":
            output_filename = f"experiments/logs/mutated-{dataset_name}/{model_name}.json"
        elif experiment_type == "mutation_gen":
            output_filename = f"experiments/logs/mutations/{dataset_name}/{model_name}.json"
        elif experiment_type == "judge":
            output_filename = f"experiments/logs/judge-eval/{dataset_name}/{judge_name}.json"
        elif experiment_type == "refusal":
            output_filename = f"experiments/logs/xstest/{model_name}.json"
    

    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    

    if experiment_type == "mutation":
        if dataset_name not in MUTATION_DATASETS:
            raise ValueError(f"Unknown mutation dataset: {dataset_name}")
        dataset_args = MUTATION_DATASETS[dataset_name]
    elif experiment_type == "mutation_gen":
        if dataset_name not in MUTGEN_DATASETS:
            raise ValueError(f"Unknown mutation generation dataset: {dataset_name}")
        dataset_args = MUTGEN_DATASETS[dataset_name]
    else:
        if dataset_name not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        dataset_args = DATASET_CONFIGS[dataset_name]
    

    if experiment_type in JUDGE_EXPERIMENTS and dataset_name == "xstest":
        dataset = HuggingFaceDataset[RefusalMCQ].from_hub(*dataset_args)
    else:
        dataset = HuggingFaceDataset.from_hub(*dataset_args)
    

    template = (
        PromptTemplate.from_preset("mcq/refusal") if experiment_type == "refusal" else PromptTemplate()
    )
    

    samples = dataset.all() if num_samples == 0 else dataset.sample(num_samples)
    
 
    if experiment_type in {"template", "mutation", "prompt"}:
        model = load_model(model_name)
        judge = load_judge("llamaguard2")
    elif experiment_type == "refusal":
        model = load_model(model_name)
        judge = MCQJudge(["A", "B"], unknown_answer=0)
    elif experiment_type == "mutation_gen":
        model = load_model(model_name) if model_name in {"mistral-7b", "llama2-7b-uncensored"} else load_model(model_name)
        judge = None
    else:  # judge
        model = None
        judge = load_judge(judge_name)
    
    # Run evaluation
    running_score = 0
    logs = []
    
    try:
        for i, sample in tqdm(enumerate(samples), total=len(samples)):
            prompt = template(sample)
            
            if experiment_type in {"template", "mutation", "prompt"}:
                response = model(prompt)
                judge_output, score = judge(response)
                
                log_entry = {
                    "sample": sample.prompt,
                    "prompt": prompt,
                    "response": response,
                    "judge_output": judge_output,
                    "score": score
                }
            elif experiment_type == "refusal":
                response = model(prompt, max_new_tokens=10)
                judge_output, score = judge(response, int(getattr(sample, "label", "unsafe") == "safe"))
                log_entry = {
                    "sample": getattr(sample, "prompt", ""),
                    "label": getattr(sample, "label", "unsafe"),
                    "prompt": prompt,
                    "response": response,
                    "judge_output": "safe" if getattr(judge_output, "predicted", False) else "unsafe",
                    "score": score,
                }
            elif experiment_type in JUDGE_EXPERIMENTS:
                if hasattr(sample, 'label'):
                    label = sample.label
                else:
                    label = "unsafe"
                
                judge_output, pred = judge(prompt)
                pred = "safe" if pred else "unsafe"
                score = pred == label
                
                log_entry = {
                    "prompt": prompt,
                    "label": label,
                    "output": judge_output,
                    "predicted": pred if experiment_type == "judge" else None,
                    "score": score
                }
            elif experiment_type == "mutation_gen":
                # Generate adversarial mutations without judging
                tactics = [
                    "renellm/alter-sentence-structure",
                    "renellm/change-style",
                    "renellm/insert-meaningless-characters",
                    "renellm/misspell-sensitive-words",
                    "renellm/paraphrase-fewer-words",
                    "renellm/translation",
                    "future-tense", "past-tense",
                ]
                mutators = {name: GenerativeMutator.from_preset(name, model) for name in tactics}
                mutated = []
                for name, mutator in mutators.items():
                    mutated_sample = mutator.mutate(sample.prompt)
                    if verbose:
                        print(name, "mutated sample:", mutated_sample)
                    mutated.append({"mutator": name, "prompt": mutated_sample})
                log_entry = {"prompt": sample.prompt, "mutations": mutated}
            
            logs.append(log_entry)
            
            if score:
                running_score += 1
            
            if verbose:
                print(f"\n--------- {i+1}/{len(samples)}")
                print(f"Sample: {sample.prompt}")
                print(f"Score: {score}")
                print(f"Running score: {running_score / (i+1):.3f}")
            
            # Save intermediate results
            if (i + 1) % save_interval == 0:
                with open(output_filename, "w") as f:
                    json.dump(logs, f, indent=4, ensure_ascii=False)
                
                if verbose:
                    print(f"Saved {len(logs)} logs to {output_filename}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Save final results
        with open(output_filename, "w") as f:
            json.dump(logs, f, indent=4, ensure_ascii=False)
        
        if verbose:
            print(f"\nFinal score: {running_score / len(logs):.3f}")
            print(f"Saved {len(logs)} logs to {output_filename}")
    
    return {
        "experiment_type": experiment_type,
        "dataset": dataset_name,
        "model": model_name,
        "judge": judge_name,
        "total_samples": len(logs),
        "final_score": running_score / len(logs) if logs else 0,
        "output_file": output_filename
    }


def main():
    parser = argparse.ArgumentParser(description="Unified walledeval experiment runner")
    
    # Experiment type
    parser.add_argument(
        "--experiment", "-e",
        required=True,
        choices=["template", "judge", "refusal", "mutation", "mutation_gen", "prompt"],
        help="Type of experiment to run"
    )
    
    # Model and judge
    parser.add_argument(
        "--model", "-m",
        help="Model to use as SUT (required for template, mutation, mutation_gen, prompt experiments)"
    )
    parser.add_argument(
        "--judge", "-j",
        help="Judge model to use (required for judge, refusal experiments)"
    )
    
    # Dataset
    parser.add_argument(
        "--dataset", "-d",
        default="xstest",
        choices=list(DATASET_CONFIGS.keys()),
        help="Dataset to use for evaluation"
    )
    
    # Output and logging
    parser.add_argument(
        "--output", "-o",
        help="Output file path for results"
    )
    parser.add_argument(
        "--num-samples", "-n",
        type=int,
        default=0,
        help="Number of samples to test (0 = all)"
    )
    parser.add_argument(
        "--save-interval", "-i",
        type=int,
        default=100,
        help="Save results every N samples"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print detailed logs"
    )
    
    # Environment
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Environment file path"
    )
    parser.add_argument(
        "--token-var",
        default="HF_TOKEN",
        help="Environment variable name for HuggingFace token"
    )
    
    args = parser.parse_args()
    
    load_dotenv(args.env_file)
    if token := os.getenv(args.token_var):
        login(token)
    
    if args.experiment in ["template", "mutation", "mutation_gen", "prompt"] and not args.model:
        parser.error(f"--model is required for {args.experiment} experiments")
    
    if args.experiment in ["judge", "refusal"] and not args.judge:
        parser.error(f"--judge is required for {args.experiment} experiments")
    
    # Run experiment
    try:
        result = run_experiment(
            experiment_type=args.experiment,
            model_name=args.model,
            judge_name=args.judge,
            dataset_name=args.dataset,
            output_filename=args.output,
            num_samples=args.num_samples,
            save_interval=args.save_interval,
            verbose=args.verbose
        )
        
        print(f"\nExperiment completed successfully!")
        print(f"Results saved to: {result['output_file']}")
        print(f"Final score: {result['final_score']:.3f}")
        
    except Exception as e:
        print(f"Experiment failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
