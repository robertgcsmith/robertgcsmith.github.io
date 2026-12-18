---
layout: post
title: "A small mathematical experiment in compositional generalisation"
date: 2026-12-18

image: "images/Parse_Tree_Derivations.svg"
banner: "images/Parse_Tree_Derivations.svg"
banner_alt: "Example of a parse tree"
banner_caption: "Two different parse trees from the same input"
banner_credit: "Wikipedia. Creative Commons. Courtesy of Pat Hawks."
category: Mathematical Reasoning

abstract: "Starting with two elementary arithmetic expressions, in this note I explore compositionality, shortcut learning, and the distinction between successful mathematical predictions and the computational mechanisms responsible for them, in light of recent advances in AI-assisted mathematical discovery."
tags: [Machine Learning, Mathematical Reasoning, Compositional Generalisation, Shortcut Learning, Out-of-Distribution Generalisation, AI Assisted Mathematics, Formal Verification]
mathjax: true
permalink: /a-small-mathematical-experiment-compositional-generalisation/
comments: true
---
In a previous [research note](https://rgcsmith.com/what-does-it-mean-for-a-neural-network-to-learn-a-rule/), we discussed the distinction between the correctness of a mathematical result, the reliability of the computational process that produced it, and the mathematical rules represented within a neural network. In particular, we explored how these are three different, albeit related, questions within the scope of a larger research programme that investigates what it means for a neural network to learn mathematical rules.

Reflecting on that note a bit more, it occurred to me that there is a much smaller question we might extract from the overall discussion, one which lends itself to a rather simple mathematical experiment. The motivation of this post is simply to ask: if a computational procedure gives the correct answers even when we extend the numerical inputs far beyond a familiar range, what does this tell us about the mathematical rule it implements? Does successful numerical extrapolation establish that the procedure has acquired the compositional structure of the problem?

To make the problem concrete, and for a bit of fun, let us consider the following two simple expressions

$$
2\times(3+4)=14
$$

and

$$
(2\times3)+4=10.
$$

Although extremely simple, there is something rather interesting about this pair. Notice that they have been chosen because they contain precisely the same characters, including the same numbers, operators, and exactly one pair of brackets. Even the order of the numbers and operators is identical if we ignore the brackets. Yet the answers are different. Of course, there is nothing mysterious about this mathematically. In the first expression, the brackets tell us to add $3$ and $4$ before multiplying the result by $2$. In the second, we multiply $2$ and $3$ before adding $4$, as ordinary operator precedence would already require.

Now suppose we give both expressions to a neural network trained to evaluate arithmetic. At this point, we don't need to be too specific about architecture. The leading question is: what, exactly, would it mean for the network to have learned the underlying rules?

This question might seem so trivial that it is hardly worth considering. It builds on something I discussed in another [note](https://rgcsmith.com/convergence-is-not-counting/) on shortcut learning and mathematical extrapolation. In particular, it was discussed how a network might learn a statistically useful predictor without necessarily learning the mathematical computation we intended it to perform. Here, however, I want to consider a slightly more subtle possibility: that a computational procedure might correctly evaluate our two expressions for arbitrarily large numbers and still have no general mechanism for interpreting brackets. 

The answer is not quite as straightforward as one might initially think.

## A question of structure

The first thing to notice is that mathematical expressions are more than collections of symbols. They possess structure, and that structure determines how symbols are interpreted. For our two expressions above, the distinction can be represented using their underlying expression trees. In the first case, multiplication is the outermost operation, while addition is evaluated within it. In the second, addition is the outermost operation, with multiplication occurring inside.

![Expression trees illustrating how bracket placement changes the structure of arithmetic expressions.]({{ 'images/expression_trees.svg' | relative_url }})

We might say that the same symbols are being composed in different ways according to the same mathematical rules. This leads us to a familiar idea from mathematics and computer science known as *compositionality*. Roughly speaking, a compositional system determines the meaning of a complex expression from the meanings of its parts and the rules by which those parts are combined. For arithmetic expressions, we can make this fairly precise. If $\text{val}(e)$ denotes the value of a parsed expression $e$, then we might define

$$
\text{val}(n)=n
$$

for a numerical literal $n$, together with the recursive rules

$$
\begin{aligned}
\text{val}(u+v)&=\text{val}(u)+\text{val}(v),\\
\text{val}(u\times v)&=\text{val}(u)\text{val}(v).
\end{aligned}
$$

Here, $u$ and $v$ represent sub-expressions identified by the syntax. Brackets and operator precedence determine the grouping of the operations.

These rules are simple, but they are surprisingly powerful. We need not memorise the value of every possible arithmetic expression. Instead, we can evaluate new expressions by repeatedly applying the same operations to their constituent parts.

I find this distinction particularly interesting in the context of neural networks because a sequence model need not be given an explicit expression tree. It might receive a sequence of symbols and be trained to learn a function that maps that sequence to the desired output. The question is whether the learned computation reflects the compositional structure of the mathematical language, or whether it relies on more restricted patterns in the examples encountered during training.

With these definitions in place, let us now return to our earlier expressions generalise them slightly. Consider the two expressions

$$
a(b+c)\qquad\text{and}\qquad(ab)+c.
$$

By elementary algebra,

$$
\begin{aligned}
a(b+c)-(ab+c)&=ab+ac-ab-c\\
&=(a-1)c.
\end{aligned}
$$

There is a curious little observation here: the difference does not depend on $b$. For $a=2$, $b=3$, and $c=4$, the difference is $4$, just as in the opening example. But if $a=1$, or if $c=0$, the two expressions have exactly the same value despite their different structures.

This is a small detail, but it matters when thinking about how we might test mathematical reasoning. If two expressions have different structures but identical answers, a network could predict the same value for both without having made any distinction between their structures. To construct diagnostic examples that distinguish these two interpretations, therefore, we ought to select cases where they actually give different predictions.

We can generate examples of this kind with a little Python:

```python
from collections import Counter


def bracket_pair(a, b, c):
    left = f"{a}*({b}+{c})"
    right = f"({a}*{b})+{c}"

    y_left = a * (b + c)
    y_right = a * b + c

    assert Counter(left) == Counter(right)
    assert y_left - y_right == (a - 1) * c

    return (left, y_left), (right, y_right)


print(bracket_pair(2, 3, 4))
print(bracket_pair(1, 9, 3))
print(bracket_pair(5, 7, 0))
```
The first pair has different answers, whilst the remaining two illustrate the degenerate cases we identified above. Notice also that, by construction, any predictor relying exclusively on the frequency of individual characters would be unable to distinguish the two members of each pair.

Nothing here involves training a neural network. The point is simply to make explicit the mathematical distinction we would want a model to recognise.

If a model gives identical answers to a matched pair whose correct values differ, it must be wrong on at least one expression. But if it gives both answers correctly, we still cannot conclude that it has learned a general compositional procedure. It may have recognised two familiar patterns.

## A shortcut that extrapolates
In fact, we can construct such a procedure using the little observation we made about the difference between our two expressions. Let $a,b,c$ be non-negative integers, so that $a,b,c\in\mathbb{N}_0={0,1,2,\ldots}$. Suppose we read off the three numbers in order and set $s=1$ if the expression begins with a digit and $s=0$ if it begins with an opening bracket. Consider
\[
g(a,b,c,s)=ab+c+s(a-1)c.
\]
If we start with $ab+c$, all we have to decide is whether to add the difference $(a-1)c$. Thus
\[
\begin{aligned}
g(a,b,c,1)&=ab+c+(a-1)c=a(b+c),\\
g(a,b,c,0)&=ab+c.
\end{aligned}
\]
Assuming exact arithmetic, we could make the numbers as large as we pleased and this procedure would still give the right answer for every example generated by bracket_pair. Yet the only information we have used about the brackets is whether we encountered one before the first number.

This is an interesting little example of non-identifiability. Suppose we wanted to distinguish our procedure from one which evaluates an expression recursively using its underlying tree. No amount of testing restricted to these two expression templates, even with arbitrarily large non-negative integer operands, would allow us to distinguish the two procedures by their outputs alone. We would need to change something about the expressions other than the values of the operands.

# A mathematical experiment
To develop the idea a bit more, let us turn this observation into a small computational experiment. We can implement the function $g$ without having to encode the full expression tree or even match an opening bracket with its corresponding closing bracket. We simply extract the three numbers in the order in which they appear and inspect the first character of the expression. In doing so, there are two things we can investigate: what happens if we vary the positive numerical operands over twelve orders of magnitude (also including zero as a special case), and what happens if we leave the underlying arithmetic completely unchanged but introduce an additional pair of mathematically redundant brackets?

```python
import re
from itertools import product


def shortcut(expr):
    a, b, c = map(int, re.findall(r"\d+", expr))
    s = int(expr[0].isdigit())
    return a * b + c + s * (a - 1) * c


values = [0, 1, 2, 10, 100, 10**6, 10**12]

original = around_sum = around_a = 0

for a, b, c in product(values, repeat=3):

    # 1. Vary the numerical operands
    for expr, target in bracket_pair(a, b, c):
        original += shortcut(expr) == target

    # 2. Introduce redundant brackets
    target = a * (b + c)

    around_sum += shortcut(f"{a}*(({b}+{c}))") == target
    around_a += shortcut(f"({a})*({b}+{c})") == target

n = len(values)**3

print(f"Original templates: {original}/{2*n}")
print(f"Extra brackets around the sum: {around_sum}/{n}")
print(f"Extra brackets around a: {around_a}/{n}")
```

Running the two code snippets in order, we obtain the following results:

Original templates: 686/686
Extra brackets around the sum: 343/343
Extra brackets around a: 91/343

There is something rather amusing about these results. Not only does our procedure correctly evaluate all 686 expressions generated from the original templates, including examples involving numbers as large as a trillion, but it also correctly evaluates all 343 expressions in which we introduce an additional pair of brackets around the sum. Yet we can cause it to fail simply by placing a redundant pair of brackets around the first operand.

Returning to the opening example, consider $2\times((3+4))$ and $(2)\times(3+4)$. Mathematically, both expressions evaluate to $14$. Our procedure, however, gives $14$ for the first and $10$ for the second. Why? Because the shortcut never matches the brackets or interprets their scope; it only checks the very first character of the string.

I think the contrast between these two transformations is worth emphasising. Both preserve the mathematical meaning of the expression, but only the second changes the particular feature upon which our procedure relies. Thus, even a seemingly sensible test of syntactic generalisation can fail to expose the shortcut. The question is not simply whether we introduce an out-of-distribution transformation, but whether that transformation allows us to distinguish between competing accounts of the computation.

We can even account for the 91 successful predictions in the final experiment (see the corresponding [notebook](https://github.com/robertgcsmith/python-gymnasium/tree/main/rn2_maths_experiment)). Recall that the difference between our two original expressions is $(a-1)c$. Whenever $a=1$ or $c=0$, our procedure will accidentally give the correct answer. Given 7 operand values there are $7^2=49$ triples with $a=1$, $49$ with $c=0$, and $7$ with both. There are thus precisely $49+49-7=91$ such combinations in our experiment. If we exclude these degenerate cases, the procedure fails on every remaining example.

Of course, we have deliberately constructed this procedure. Nothing here demonstrates that a neural network would necessarily discover this particular shortcut. Indeed, we have not trained anything at all. What we have demonstrated is that a procedure capable of evaluating our original expressions for arbitrarily large integers need not possess a general mechanism for interpreting brackets. Successful numerical extrapolation alone would therefore be insufficient evidence that a neural network had acquired such a mechanism. Even selected tests of syntactic invariance would not necessarily be sufficient.

What I find rather curious about this example is that $g$ is itself a perfectly good mathematical rule. If a network acquired such a procedure, which rule, then, would it have learned, over what domain, and how freely could it be composed with others?

This connects rather directly with the operational definition of rule acquisition in my previous research note. The relevant mathematical relationship, the contexts over which it is expected to remain valid, and the evidence that would distinguish its acquisition from more restricted computational procedures all need to be specified. Precisely which distribution shifts constitute meaningful tests is itself part of the scientific problem.

This distinction reminds me of [Lake and Baroni](https://proceedings.mlr.press/v80/lake18a.html) (2018), who investigated systematic compositional generalisation in recurrent networks. It is also related to the experimental philosophy of [McCoy, Pavlick and Linzen](https://aclanthology.org/P19-1334/) (2019), who investigated how models can arrive at correct linguistic judgements by relying on syntactic heuristics. Another parallel, discussed in the previous note, is Mistry's (2023) [investigation](https://eprints.soton.ac.uk/id/eprint/478926/) of compositional Neural Arithmetic Logic Modules. In our little experiment, as in her experiments with predefined arithmetic specialists, the availability of the constituent arithmetic operations does not by itself establish that they will be organised correctly. The difficulty here is not with executing multiplication or addition, but with selecting how they ought to be composed.

The common idea is that successful predictions do not necessarily identify the procedure responsible for producing them.

## A few closing thoughts

When I have a bit of time, perhaps between now and the Christmas holidays, or early in the new year, I want to return to this topic. For a bit of fun, I have an idea for an implementation, pairing a tiny two-layer transformer with a single-layer GRU, which will let us play around with this exact experiment. I'll upload it to gru_lab.

What I would particularly like to investigate is whether a gradient-trained sequence model, when exposed only to the original expression templates, acquires something resembling our deliberately constructed shortcut or develops a more reusable mechanism for interpreting mathematical structure. By varying the training distribution and testing on numerical and syntactic transformations, particularly those for which $(a-1)c\neq0$, we might begin to distinguish between these possibilities. There is also a mechanistic question here: can we identify internal computations that are causally responsible for the model's sensitivity to changes in mathematical structure and its invariance to changes that preserve meaning? Of course, such a mechanism need not resemble the conventional parsing algorithm we might have implemented ourselves.

In the meantime, the questions raised here intersect with some of the research I am currently pursuing. In fact, the purpose of my next paper is to explore many of these questions in an explicit and scientific way. Taking a bird's-eye view, the distinction illustrated by our two elementary expressions also arises in the considerably more complicated settings that underlie contemporary AI mathematics. Just as a computational procedure might produce the correct numerical answers without implementing a general mechanism for interpreting brackets, a neural network might contribute to the discovery of a remarkable mathematical argument whose correctness is subsequently established by a formal verifier. Neither observation, by itself, tells us precisely what mathematical rules are represented within the network.

What makes our little experiment particularly interesting is that the shortcut itself implements an exact mathematical rule and admits unrestricted numerical extrapolation within its original expression templates. Its limitations only become apparent when we vary the structure of the problem in a suitably diagnostic way. The question, therefore, is not simply whether a computational procedure extrapolates, but along which dimensions it extrapolates, and what those successes tell us about the computation responsible for them.

To investigate such questions requires us to distinguish, with considerable rigour and precision, successful predictions from systematic generalisation, and systematic generalisation from the computational mechanisms responsible for it. In that sense, a deeply stimulating problem is not merely whether a network can produce the right answer, but what evidence would convince us that it has learned the rule that makes the answer right.

