---
layout: post
title: "Research notes #2: What does it mean for a neural network to learn a rule?"
date: 2026-12-11

image: "images/Parse_Tree_Derivations.svg"
banner: "images/Parse_Tree_Derivations.svg"
banner_alt: "Example of a parse tree"
banner_caption: "Two different parse trees from the same input"
banner_credit: "Wikipedia. Creative Commons. Courtesy of Pat Hawks."
category: Mathematical Reasoning

abstract: "What does it mean for a neural network to learn a mathematical rule? Starting with two elementary arithmetic expressions, in this note I explore compositionality, shortcut learning, and the distinction between successful mathematical predictions and the computational mechanisms responsible for them, in light of recent advances in AI-assisted mathematical discovery."

tags: [Machine Learning, Mathematical Reasoning, Compositional Generalisation, Shortcut Learning, Out-of-Distribution Generalisation, AI Assisted Mathematics, Formal Verification]

mathjax: true
permalink: /what-does-it-mean-for-a-neural-network-to-learn-a-rule/
comments: true
---
I recently had to give a presentation about a paper that I am working on. It was about mathematical reasoning and extrapolation. One of the opening points of my talk highlighted how, in motivating the work, I found myself returning to what seems to be a fundamental tension in modern AI research. On the one hand, we have entered an age of mathematical breakthrough, with modern reasoning systems contributing to some remarkably difficult mathematical problems. One of the most recent examples is the astonishing proof of the [Riemann hypothesis](https://en.wikipedia.org/wiki/Riemann_hypothesis), which I wrote about [here](https://tracingcurves.wordpress.com/2026/11/23/the-music-of-the-primes-and-the-string-vacuum/). On the other hand, we have empirical evidence from a number of studies of language models that suggest they remain sensitive to relatively elementary variations in something as simple as primary school arithmetic. How can both things be true?

There is also another question, which points back to a discussion in a [previous research note](https://rgcsmith.com/convergence-is-not-counting/): namely, how much of mathematical reasoning needs to be learned inside a neural network, and how much can emerge from the interaction between learned heuristics, systematic search, and external tools? A mathematical result might be rigorously verified without establishing that the neural network responsible for proposing it possesses an internally reliable implementation of the underlying mathematical rules. To put it more pointedly, the success of the wider system and the computational procedures learned by the model are not quite the same question. In fact, they raise separate (albeit related) lines of scientific inquiry.

Some insight can be gleaned, I think, in distinguishing a neural network from the larger computational process in which it operates. In addition to mathematical reasoning, which, increasingly, I am learning has significant crossover with the study of causal reasoning, there are at least four other important components: reinforcement alongside search, verification, and tool use mentioned earlier. Consider first that, when an AI system contributes to the solution of an open mathematical problem, we should not necessarily picture a single neural network producing an entire argument in one uninterrupted act of deduction. There are several different computational processes involved, and it is useful to distinguish them. A model might generate candidate mathematical arguments, explore alternative approaches, or revise an unsuccessful line of reasoning. Its outputs might then be checked using numerical calculations, symbolic computation, or a formal proof assistant such as [Lean](https://lean-lang.org/). In the latter case, the formal checker establishes whether a proposed derivation follows from the stated assumptions according to the rules of the formal system. The neural network does not necessarily need to implement those logical rules reliably within its own parameters. This is what makes the combination of probabilistic generation and deterministic verification particularly interesting.

It is also noteworthy that a proof found at the first attempt and one found after several thousand unsuccessful attempts may be equally valid. If, however, we wanted to know how likely the model was to find a proof of the next problem we gave it, then we may become more discriminating and focus our interest in the unsuccessful attempts. I think there is also tremendous subtlety between the fact that mathematical discovery is itself evidence about the capability of the system that produced it, and, in turn, how much evidence is actually supplied for any particular account of its internal computation. Furthermore, collections of heuristics can collectively produce structured computations. Neural networks can discover surprisingly systematic mathematical algorithms, and mathematical rules can be acquired through statistical learning, with distributed neural mechanisms able to implement surprising systematic algorithms. So the picture really does seem to be composed of a delicate confluence of factors. It is not as simple as "underlying mathematical rules learned" *or* "statistical shortcut exploited".

From the view of a research scientist, the difficulty lies in how the balance between these factors seems to differ from one discovery to another. Not every breakthrough has involved a proof assistant or an explicitly scaffolded search procedure, whilst claims about learning underlying mathematical rules in essentially all cases are hotly contested. I think the distinction between the validity of a mathematical object and the statistical properties of its discovery process is worth emphasising. 

Indeed, an interesting contrast is provided by [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217). In studying small transformers trained to perform modular addition, the authors found that the networks they examined made use of Fourier representations and trigonometric identities. There is a lovely mathematical idea here. We can add two numbers modulo $p$ by adding the corresponding angles on a circle. It is quite possible, then, for a network to learn a systematic procedure by statistical means and for that procedure to look rather different from the one we had in mind. This highlights that we should be a bit cautious drawing too much of a hard line between statistical pattern recognition and mathematical rule learning. But, then, if they are not necessarily mutually exclusive categories, this would raise a very interesting philosophical, and technical, point: what sense can we make of intermediate regimes in which a model acquires a partially correct algorithm supplemented by memorised corrections and distribution specific approximations?

## Some more empirical considerations
At present I think, as an operational and experimental starting point, it is reasonable to establish the following definition: *A neural network exhibits evidence of mathematical rule acquisition when it develops a reusable computational mechanism that preserves the relevant mathematical relationships across systematically varied contexts, with internal causal behaviour consistent with those relationships*. In practice, an important consequence of this definition is that it requires looking beyond purely in-distribution accuracy  to investigate whether the learned computation generalises systematically and reproducibly under distribution shifts relevant to the mathematical rule in question. Precisely which distribution shifts constitute meaningful tests of that rule is itself part of the scientific problem.

But to further detail the complexity of the matter, let's break down the picture a bit more.

In [Anthropic's August 2026 investigation of the Riemann zeta function](https://www.anthropic.com/research/riemann-zeta), Claude initially tried 650 unsuccessful ideas before coordinating approximately 60 subagents, carrying out thousands of numerical checks and eventually improving a longstanding bound concerning zeros on the critical line. This was a separate result from the subsequent Riemann hypothesis development, but it illustrates the importance of computational search, testing, and backtracking. Such processes allow a model to consider alternatives rather than committing to its first proposed solution. Reinforcement learning provides another part of this picture. By rewarding successful outcomes, sometimes using automatically verifiable answers, it can encourage models to develop more effective reasoning strategies. There are interesting examples of this in [OpenAI's work on reasoning models](https://openai.com/index/learning-to-reason-with-llms/) and in [Logic-RL](https://arxiv.org/abs/2502.14768), where training on verifiable logic problems produced improvements on other mathematical benchmarks. It is important, however, to distinguish strategies learned during training from search and verification performed when the model is actually solving a problem.

Human mathematical expertise can also play an important role. In the [Riemann hypothesis development](https://math.uwaterloo.ca/~mrubinst/alpoge_claude_grh/), Alpöge worked with Claude over approximately six weeks, contributing mathematical direction while the model helped develop and formalise the argument. Yet the balance of human and machine contributions differs considerably between examples. [OpenAI's account of the Erdős unit distance result](https://openai.com/index/model-disproves-discrete-geometry-conjecture/) describes a general purpose reasoning model generating the original proof without a specialised proof-search scaffold, followed by mathematical verification and exposition by human researchers. Again, it is worth emphasising that there is currently no single recipe underlying every recent achievement.

There is another aspect that I find equally fascinating: the ability to make unexpected connections between different areas of mathematics. The Erdős result is a rather striking example. The original problem concerns configurations of points in the Euclidean plane, yet the new construction uses ideas from algebraic number theory, including number fields, lattices and class field towers. The [accompanying mathematical paper](https://arxiv.org/abs/2605.20695) explains how these ideas can be brought together to produce a construction that had previously been overlooked. One possible explanation for such behaviour is that neural networks learn representations encoding useful relationships between mathematical concepts, allowing knowledge from different domains to inform new arguments. We might imagine a high-dimensional representational space in which mathematical structures are related through their shared properties. In theoretical physics, my colleagues and I used to imagine something similar and called it "theory space". The picture served as a conceptual aid as we considered how one corner of theory space, containing well established results, might map to another corner of theory space. However, returning to an ML context, this remains an intuition rather than an established account of how the model discovered the connection. In particular, we cannot infer from the resulting proof that the relevant concepts are geometrically close in the model's embedding space. (In fact, I think this represents the basis for a set of interesting research questions).

This leads us naturally to compositional generalisation. Mathematical discovery does not always require inventing entirely new axioms or mathematical operations. Sometimes the achievement lies in combining existing ideas in a configuration that nobody has previously considered. Search can help explore these combinations, while a verifier can reject invalid candidates. There are other interesting illustrations of this general approach, including DeepMind's [AlphaTensor](https://deepmind.google/blog/discovering-novel-algorithms-with-alphatensor/) and [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), which use learned search or evolutionary procedures to discover improved algorithms. More recently, [systems for AI-driven formal proof search](https://arxiv.org/abs/2605.22763) have demonstrated the ability to resolve selected open mathematical problems. These results suggest that learned heuristics, systematic exploration and verification can work together in remarkably powerful ways. They do not, however, establish that every model has learned universally applicable mathematical rules, or that success on an unfamiliar theorem necessarily implies reliable extrapolation across every related problem.

Indeed, there is evidence that particular neural models can succeed in mathematics while remaining surprisingly sensitive to changes that ought not to matter. Mirzadeh et al. (2024), in [*GSM-Symbolic*](https://machinelearning.apple.com/research/gsm-symbolic), found that changing numerical values or introducing irrelevant information could substantially affect performance on grade-school mathematical problems. Shojaee et al. (2025), in [*The Illusion of Thinking*](https://machinelearning.apple.com/research/illusion-of-thinking), identified sharp limitations in the reasoning models they studied as the complexity of controlled puzzles increased. There is also the rather curious work of [Xie et al.](https://arxiv.org/abs/2410.14979), who investigated how modifying familiar cognitive-reflection problems can reveal sensitivity to previously encountered problem patterns.

Perhaps even more interesting is the paper by Nikankin et al. (2025), [*Arithmetic Without Algorithms: Language Models Solve Math with a Bag of Heuristics*](https://proceedings.iclr.cc/paper_files/paper/2025/hash/8c5f30296296d2ae402ebbd09aaa9c12-Abstract-Conference.html). Using causal analysis of neural components, the authors found evidence that arithmetic behaviour in the models they examined depended on collections of relatively simple numerical heuristics rather than a single systematic arithmetic algorithm. Of course, these findings concern particular models and tasks; they are not a proof that all neural networks necessarily operate in this way. But it gives some empirical evidence that a neural network need not possess an internally infallible mathematical rule engine to contribute to a successful mathematical discovery. It may generate promising ideas, draw on relationships between different domains, and participate in a larger process of exploration and verification. At the same time, none of those capabilities guarantees that it will apply an elementary rule consistently when a familiar problem is presented in a slightly unfamiliar form.

## A mathematical experiment
As I have said, the correctness of a mathematical result, the reliability of the computational process that produced it, and the mathematical rules represented within the neural network are three different questions. And it is the last of these that I want to think about here.

To make the problem concrete, and for a bit of fun, let us consider a simple arithmetic question. Consider the following two expressions:

$$
2\times(3+4)=14
$$

and

$$
(2\times3)+4=10.
$$

Although very simple, there is something rather interesting about this pair. Intentionally, I've ensured both expressions contain the same symbols and operators, and one pair of brackets. Even the order of the numbers and the operators is idenitical, if we ignore the brackets. Yet, as one will understand from primary school arithmetic, the answers are different. Of course, there is nothing mysterious about this mathematically. The brackets determine the scope of the operations. In the first expression, we add $3$ and $4$ before multiplying the result by $2$. In the second, we multiply $2$ and $3$ before adding $4$.

Now suppose we give both expressions to a neural network trained to evaluate arithmetic. At this point, we don't need to be too specific about architecture. The leading question is: what, exactly, would it mean for the network to have learned the underlying rules?

This question might seem so trivial that it is hardly worth considering. It builds on something I discussed in my [previous research note](https://rgcsmith.com/convergence-is-not-counting/), concerning shortcut learning and mathematical extrapolation. There, I discussed briefly how a neural network might learn a statistically useful predictor without necessarily learning the mathematical computation we intended it to perform. A network may achieve low training loss, generalise successfully to familiar examples, and yet fail when we alter properties of the input distribution. In this post, let us instead suppose a neural network gives the correct answer to both of our expressions. Has it learned arithmetic, or has it learned something about the patterns of symbols it has previously encountered?

The answer is not quite as straightforward as one might initially think.

## A question of structure

The first thing to notice is that mathematical expressions are more than collections of symbols. They possess structure, and that structure determines how symbols are interpreted. What we have is a very simple example of mathematical structure, wherein, for our two expressions, the distinction can be represented using their underlying expression trees. In the first case, multiplication is the outermost operation, while addition is evaluated within it. In the second, addition is the outermost operation, with multiplication occurring inside.

![Expression trees illustrating how bracket placement changes the structure of arithmetic expressions.]({{ 'images/expression_trees.svg' | relative_url }})

We might say that the same symbols are being composed in different ways according to the same mathematical rules. This leads us to a familiar idea from mathematics and computer science: *compositionality*. Roughly speaking, a compositional system determines the meaning of a complex expression from the meanings of its parts and the rules by which those parts are combined. So, in the present case, for arithmetic expressions we can make this fairly precise. If $\text{val}(e)$ denotes the value of a parsed expression $e$, then we might define

$$
\text{val}(n)=n
$$

for a numerical literal $n$, together with the recursive rules

$$
\begin{aligned}
\text{val}(u+v)
&=\text{val}(u)+\text{val}(v),\\
\text{val}(u\times v)
&=\text{val}(u)\text{val}(v).
\end{aligned}
$$

Here, $u$ and $v$ represent subexpressions identified by the syntax. Parentheses and operator precedence determine which subexpressions are combined first.

These rules are simple, but they are surprisingly powerful. We need not memorise the value of every possible arithmetic expression. Instead, we can evaluate new expressions by repeatedly applying the same operations to their constituent parts.

I find this distinction particularly interesting in the context of neural networks because a sequence model does not ordinarily begin with an explicit expression tree. It receives a sequence of symbols and must learn some function that maps that sequence to the desired output.

The question is whether the learned function reflects the compositional structure of the mathematical language, or whether it relies on predictive patterns that work over the examples encountered during training.

Let us generalise our opening example slightly. Consider the two expressions

$$
a(b+c)
\qquad\text{and}\qquad
(ab)+c.
$$

By elementary algebra,

$$
\begin{aligned}
a(b+c)-(ab+c)
&=ab+ac-ab-c \\
&=(a-1)c.
\end{aligned}
$$

There is a curious little observation here: the difference does not depend on $b$.

For $a=2$, $b=3$, and $c=4$, the difference is $4$, just as in the opening example. But if $a=1$, or if $c=0$, the two expressions have exactly the same value despite their different structures.

This is a small detail, but it matters enormously when thinking about how we might test mathematical reasoning.

If two expressions have different structures but identical answers, a network could predict the same value for both without having made any distinction between their mathematical meanings.

To construct useful diagnostic examples, therefore, we ought to select cases where competing interpretations actually give different predictions.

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

In fact, we can construct such a procedure using the little observation we made about the difference between our two expressions. Let $a,b,c$ be non-negative integers, so that $a,b,c\in\mathbb{N}_0=\{0,1,2,\ldots\}$. Suppose we read off the three numbers in order and set $s=1$ if the expression begins with a digit and $s=0$ if it begins with an opening bracket. Consider

$$
g(a,b,c,s)=ab+c+s(a-1)c.
$$

If we start with $ab+c$, all we have to decide is whether to add the difference $(a-1)c$. Thus

$$
\begin{aligned}
g(a,b,c,1)&=ab+c+(a-1)c=a(b+c),\\
g(a,b,c,0)&=ab+c.
\end{aligned}
$$

Assuming exact arithmetic, we could make the numbers as large as we pleased and this procedure would still give the right answer for every example generated by `bracket_pair`. Yet the only information we have used about the brackets is whether we encountered one before the first number.

To develop the idea a bit more, let's now turn this observation into a small computational experiment. We can implement the function $g$ without having to encode the full expression tree or even match an opening bracket with its corresponding closing bracket. We simply extract the three numbers in the order in which they appear and inspect the first character of the expression. In doing so, there are two things we can investigate: 1) what happens if we vary the numerical operands over twelve orders of magnitude? 2) What happens if we leave the underlying arithmetic completely unchanged, but introduce an additional pair of mathematically redundant brackets?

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

Running this code, we see something remarkable amusing in the result. We evaluate all 686 expressions, including examples involving numbers as large as a trillion. Yet we can cause it to fail by placing a redundant pair of brackets around the number two.

Returning to the opening example, consider $2\times((3+4))$ and $(2)\times(3+4)$. Mathematically, both expressions evaluate to $14$. Our procedure, however, gives $14$ for the first and $10$ for the second. Why? Because the shortcut procedure $g$ never actually reads or matches the brackets—it only checks the very first character of the string.

We can even account for the 91 successful predictions in the final experiment (see the corresponding [notebook](https://github.com/robertgcsmith/python-gymnasium/tree/main/rn2_maths_experiment)). Recall that the difference between our two original expressions is $(a-1)c$. Whenever $a=1$ or $c=0$, our procedure will accidentally give the correct answer. Given 7 operand values there are $7^2=49$ triples with $a=1$, $49$ with $c=0$, and $7$ with both. There are thus precisely $49+49-7=91$ such combinations in our experiment. If we exclude these degenerate cases, the procedure fails on every remaining example.

Of course, we have deliberately constructed this procedure. Nothing here demonstrates that a neural network would necessarily discover this particular shortcut. Indeed, we have not trained anything at all. What we have demonstrated is that a procedure capable of evaluating our original expressions for arbitrarily large integers need not possess a general mechanism for interpreting brackets. Successful numerical extrapolation alone would therefore be insufficient evidence that a neural network had acquired such a mechanism.

What I find rather curious about this example is that $g$ is itself a perfectly good mathematical rule. Which rule, then, has the network learned, over what domain, and how freely can it be composed with others?

This distinction reminds me of [Lake and Baroni (2018)](https://proceedings.mlr.press/v80/lake18a.html), who investigated systematic compositional generalisation in recurrent networks. It is also related to the experimental philosophy of [McCoy, Pavlick and Linzen (2019)](https://aclanthology.org/P19-1334/), who investigated how models can arrive at correct linguistic judgements by relying on syntactic heuristics.

The common idea is that successful predictions do not necessarily identify the procedure responsible for producing them.

## Some closing thoughts

When I have a bit of time, perhaps between now and Christmas holidays, or early in the new year, I want to return to this topic. For a bit of fun, I have an idea for an implementation, pairing a tiny two-layer transformer with a single layer GRU, which will let us play around with this exact experiment. I'll upload it to [gru_lab](https://github.com/robertgcsmith/gru_lab).

In the meantime, the questions raised here lie at the heart of much of the research I am currently pursuing. In fact, the purpose of my next paper is to explore many of these questions in an explicit and scientific way. Taking a bird's eye view, I suppose what I really want to highlight in this post, particularly in the context of our two elementary expressions, is that the same sort of distinction also arises in the considerably more complicated settings that underlie contemporary AI mathematics. The intuition I am trying to deliver is really about how, since a model might produce the correct numerical answers without having learned a general procedure for interpreting the brackets, the same symmetry, where a model might generate a remarkable mathematical argument whose correctness is subsequently established by a formal verifier, can equally be true. Neither observation, by itself, tells us precisely what mathematical rules are represented within the neural network. And that, to me, is the exciting part. To investigate such questions, there is a significant challenge that requires the need to distinguish, with great rigour and precision, successful predictions from systematic generalisation, and systematic generalisation from the computational mechanisms responsible for it. In that sense, a deeply stimulating problem is not whether a network can produce the right answer, but what evidence would convince us that it has learned the rule that makes the answer right.

