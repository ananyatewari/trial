# src/tools.py
import ast, operator as op
import math
from sympy import sympify

# safe arithmetic eval (restrict AST to numbers and + - * / ** parentheses)
_ALLOWED_BINOPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.Mod: op.mod}

def safe_eval_expr(expr: str):
    node = ast.parse(expr, mode='eval')
    def _eval(n):
        if isinstance(n, ast.Expression): return _eval(n.body)
        if isinstance(n, ast.Constant): 
            if isinstance(n.value, (int, float)): return n.value
            raise ValueError("Only numeric constants allowed")
        if isinstance(n, ast.BinOp):
            if type(n.op) not in _ALLOWED_BINOPS:
                raise ValueError("Op not allowed")
            return _ALLOWED_BINOPS[type(n.op)](_eval(n.left), _eval(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -_eval(n.operand)
        raise ValueError("Unsupported expression")
    return _eval(node)

def sympy_simplify(expr: str):
    return sympify(expr).evalf()
