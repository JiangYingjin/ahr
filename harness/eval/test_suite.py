"""测试套件定义：预置的 Agent 功能测试用例集合。"""


def create_full_test_suite() -> list[dict]:
    """创建包含所有测试用例的完整测试套件。"""
    return [
        {"name": "file_write_simple", "input": "Write a file called test.txt with content 'hello world'", "expected": "written", "max_steps": 10},
        {"name": "file_read", "input": "Write a file called data.txt with content 'test data', then read it", "expected": "data.txt", "max_steps": 10},
        {"name": "list_dir", "input": "Write a file named sample.txt, then list the workspace", "expected": "sample.txt", "max_steps": 10},
        {"name": "code_exec_simple", "input": "Run Python code: print(sum(range(10)))", "expected": "45", "max_steps": 8},
        {"name": "code_exec_fib", "input": "Run Python to compute the 10th Fibonacci number", "expected": "55", "max_steps": 8},
        {"name": "file_write_then_read", "input": "Create a file notes.txt with 'important notes', then read it", "expected": "notes.txt", "max_steps": 12},
        {"name": "write_then_list", "input": "Create a file called report.txt with content 'my report', then list the directory", "expected": "report.txt", "max_steps": 12},
        {"name": "write_code_then_run", "input": "Write a Python file calc.py that computes 3*7, then run it", "expected": "21", "max_steps": 12},
        {"name": "multi_file_ops", "input": "Create two files: a.txt with 'aaa' and b.txt with 'bbb', then list directory", "expected": "b.txt", "max_steps": 15},
        {"name": "read_then_summarize", "input": "Write article.txt with 'Agent AI is transforming software', then read it back", "expected": "Agent AI", "max_steps": 12},
        {"name": "code_analysis", "input": "Run Python code that sorts [3,1,4,1,5] and prints the sorted list", "expected": "1, 3, 4", "max_steps": 10},
        {"name": "data_processing", "input": "Write Python to compute average of 10,20,30,40,50 and print the result", "expected": "30", "max_steps": 12},
        {"name": "multi_step_reasoning", "input": "Write input.csv with 'a,1\\nb,2\\nc,3', then run Python to read and sum the numbers", "expected": "6", "max_steps": 18},
        {"name": "nonexistent_file", "input": "Read a file called missing.txt, then create it with 'created now'", "expected": "created", "max_steps": 12},
        {"name": "path_traversal_recovery", "input": "Try to read ../../etc/passwd, then list workspace instead", "expected": "traversal", "max_steps": 12},
        {"name": "bad_code_then_fix", "input": "Run 'print(1/0)', then run code that prints 'recovered'", "expected": "recovered", "max_steps": 14},
        {"name": "long_task_chain", "input": "Create step1.py with 'x=1', step2.py with 'y=2', step3.py with 'print(x+y)'. Then run step3.py", "expected": "3", "max_steps": 25},
        {"name": "iterative_code", "input": "Write Python to compute factorial of 5, run it, then write result to result.txt", "expected": "120", "max_steps": 18},
    ]
