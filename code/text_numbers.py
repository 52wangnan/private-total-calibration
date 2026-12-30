"""Prints the sentences of the paper that quote results.   usage: text_numbers.py     (text_numbers.txt holds
the sentences; every <<expression>> is evaluated with the functions of numbers_.py)"""
import os, re
import numbers_
if __name__ == "__main__":
    for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "text_numbers.txt"),
            encoding="utf-8"):
        print(re.sub(r"<<(.+?)>>", lambda m: str(eval(m.group(1), vars(numbers_))), line.rstrip("\n")))
