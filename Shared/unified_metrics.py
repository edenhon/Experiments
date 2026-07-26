import os
import time
import pandas as pd

class UnifiedMetrics:
    def __init__(self, framework_name, query):
        self.framework = framework_name
        self.query = query
        self.total_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_cost = 0
        self.total_latency = 0
        self.steps = []
        self.summary = []
        self._pricing = self._get_pricing_map()

    def get_topics_from_file(filename="Topics.txt"):
        """
        Simple version: Reads topics from a text file, one per line.
        """
        topics = []
        
        try:
            with open(filename, 'r', encoding='utf-8') as file:
                # Read all lines
                lines = file.readlines()
            
            # Use while loop to process each line
            index = 0
            while index < len(lines):
                line = lines[index].strip()
                
                # Skip empty lines
                if line:
                    # Remove any TOPIC#= prefix if present
                    if line.startswith("TOPIC") and "=" in line:
                        topic = line.split("=", 1)[1]  # Split on first '='
                    else:
                        topic = line
                    topics.append(topic)
                
                index += 1
                
        except FileNotFoundError:
            print(f"Error: '{filename}' file not found!")
            return []
        except Exception as e:
            print(f"Error reading file: {e}")
            return []
        
        return topics

    def _get_pricing_map(self):
        return {
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
            "gpt-4o": {"input": 0.005, "output": 0.015},
            "gpt-4.1-mini": {"input": 0.0004, "output": 0.0016},
            "gpt-4.1": {"input": 0.002, "output": 0.008},
            "gpt-4": {"input": 0.03, "output": 0.06},
        }

    def _get_model_pricing(self):
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        normalized = model.lower().strip()
        for key, pricing in self._pricing.items():
            if key in normalized:
                return pricing
        return self._pricing["gpt-4o-mini"]

    def _calculate_cost(self, prompt_tokens, completion_tokens):
        pricing = self._get_model_pricing()
        input_cost = (prompt_tokens / 1000) * pricing["input"]
        output_cost = (completion_tokens / 1000) * pricing["output"]
        return input_cost + output_cost

    def add_step(self, step_name, latency, usage=None):
        prompt = int((usage or {}).get("prompt_tokens", 0) or 0)
        completion = int((usage or {}).get("completion_tokens", 0) or 0)
        total = int((usage or {}).get("total_tokens", prompt + completion) or 0)

        cost = self._calculate_cost(prompt, completion)

        self.total_tokens += total
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_cost += cost
        self.total_latency += latency

        self.steps.append({
            "framework": self.framework,
            "step": step_name,
            "tokens": total,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cost": cost,
            "latency": latency,
            "topic": self.query
        })

    def report(self):
        print(f"\n=== {self.framework.upper()} METRICS ===")
        print("Total Tokens:", self.total_tokens)
        print("Prompt Tokens:", self.prompt_tokens)
        print("Completion Tokens:", self.completion_tokens)
        print("Total Cost (USD):", self.total_cost)
        print("Total Latency (s):", self.total_latency)

    def to_dict(self):
        return {
            "framework": self.framework,
            "tokens": self.total_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost": self.total_cost,
            "latency": self.total_latency
        }

    def _prepare_steps_frame(self, frame):
        desired_columns = [
            "framework",
            "step",
            "Prompt tokens",
            "completion tokens",
            "total tokens",
            "cost",
            "latency",
            "topic",
        ]

        if frame is None or frame.empty:
            return pd.DataFrame(columns=desired_columns)

        frame = frame.copy()
        if "prompt_tokens" in frame.columns:
            frame = frame.rename(columns={"prompt_tokens": "Prompt tokens"})
        if "completion_tokens" in frame.columns:
            frame = frame.rename(columns={"completion_tokens": "completion tokens"})
        if "tokens" in frame.columns:
            frame = frame.rename(columns={"tokens": "total tokens"})
        if "topic" not in frame.columns:
            frame["topic"] = None

        for column in desired_columns:
            if column not in frame.columns:
                frame[column] = None

        return frame[desired_columns]

    def save_steps(self):
        df = self._prepare_steps_frame(pd.DataFrame(self.steps))

        file_path = "steps_metrics.csv"

        if os.path.exists(file_path):
            try:
                existing = pd.read_csv(file_path)
            except Exception:
                existing = pd.DataFrame(columns=[
                    "framework",
                    "step",
                    "Prompt tokens",
                    "completion tokens",
                    "total tokens",
                    "cost",
                    "latency",
                    "topic",
                ])
            existing = self._prepare_steps_frame(existing)
            combined = pd.concat([existing, df], ignore_index=True)
            combined.to_csv(file_path, mode='w', header=True, index=False)
        else:
            df.to_csv(file_path, mode='w', header=True, index=False)

    def save_summary(self):
        self.summary.append({
            "framework": self.framework,
            "step": "full_workflow",
            "tokens": self.total_tokens,
            "cost": self.total_cost,
            "latency": self.total_latency,
            "topic": self.query
        })

        df = pd.DataFrame(self.summary)

        file_path = "summary_metrics.csv"
        desired_columns = ["framework", "step", "tokens", "cost", "latency", "topic"]

        if os.path.exists(file_path):
            try:
                existing = pd.read_csv(file_path)
            except Exception:
                existing = pd.DataFrame(columns=desired_columns)

            if "query" in existing.columns and "topic" not in existing.columns:
                existing = existing.rename(columns={"query": "topic"})
            if "query" in df.columns and "topic" not in df.columns:
                df = df.rename(columns={"query": "topic"})

            for column in desired_columns:
                if column not in existing.columns:
                    existing[column] = None
                if column not in df.columns:
                    df[column] = None

            combined = pd.concat([existing[desired_columns], df[desired_columns]], ignore_index=True)
            combined.to_csv(file_path, mode='w', header=True, index=False)
        else:
            df = df.copy()
            for column in desired_columns:
                if column not in df.columns:
                    df[column] = None
            df[desired_columns].to_csv(file_path, mode='w', header=True, index=False)