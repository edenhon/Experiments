import os
import time
import tiktoken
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

    def count_tokens(self, text):
        model=os.getenv('LLM_MODEL')
        print(model + " - Counting tokens for text of length:", len(text))
        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))

    def add_step(self, step_name, output, latency):

        tokens = self.count_tokens(str(output))

        prompt = int(tokens * 0.5)
        completion = int(tokens * 0.5)
        total = tokens

        # GPT-4o-mini pricing
        input_cost = (prompt / 1000) * 0.00015
        output_cost = (completion / 1000) * 0.0006
        cost = input_cost + output_cost

        self.total_tokens += total
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_cost += cost
        self.total_latency += latency

        self.steps.append({
            "framework": self.framework,
            "step": step_name,
            "tokens": total,
            "cost": cost,
            "latency": latency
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

    def save_steps(self):
        df = pd.DataFrame(self.steps)

        file_path = "steps_metrics.csv"

        if os.path.exists(file_path):
            df.to_csv(file_path, mode='a', header=False, index=False)
        else:
            df.to_csv(file_path, mode='w', header=True, index=False)

    def save_summary(self):
        self.summary.append({
            "framework": self.framework,
            "step": "full_workflow",
            "tokens": self.total_tokens,
            "cost": self.total_cost,
            "latency": self.total_latency,
            "query": self.query
        })

        df = pd.DataFrame(self.summary)

        file_path = "summary_metrics.csv"

        if os.path.exists(file_path):
            df.to_csv(file_path, mode='a', header=False, index=False)
        else:
            df.to_csv(file_path, mode='w', header=True, index=False)