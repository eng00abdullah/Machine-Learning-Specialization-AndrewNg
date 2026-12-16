<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f62fe,50:8a3ffc,100:d02670&height=220&section=header&text=Machine%20Learning%20Specialization&fontSize=42&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Andrew%20Ng%20%C2%B7%20DeepLearning.AI%20%C2%B7%20Stanford&descAlignY=58&descSize=18" width="100%"/>

<a href="https://git.io/typing-svg"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=8A3FFC&center=true&vCenter=true&width=720&lines=151+lectures.+Zero+screenshots.;Every+note+in+English+and+Arabic.;Code+that+reproduces+the+board+numbers.;Charts+drawn+for+every+idea+that+deserves+one." alt="Typing SVG" /></a>

![Courses](https://img.shields.io/badge/courses-3%2F3-0f62fe?style=for-the-badge&logo=coursera&logoColor=white)
![Lectures](https://img.shields.io/badge/lectures-151-8a3ffc?style=for-the-badge)
![Charts](https://img.shields.io/badge/charts-104-d02670?style=for-the-badge)
![Languages](https://img.shields.io/badge/notes-EN%20%2B%20AR-009d9a?style=for-the-badge)
![License](https://img.shields.io/badge/license-CC%20BY%204.0-24a148?style=for-the-badge)

**If these notes save you an evening of confusion, drop a star — it genuinely helps other learners find them.**

</div>

---

## Why this repo exists

Andrew Ng's Machine Learning Specialization is where most people start — and where most people end up with notes that are either a wall of screenshots or a copy of the slides. This repo is the opposite:

| | Typical notes repo | This repo |
|---|---|---|
| Coverage | Random weeks, abandoned halfway | **All 151 lectures, all 10 weeks, finished** |
| Language | English only | **English + Arabic, identical content** |
| Code | Copied lab solutions | **Written from scratch, output verified against the lectures** |
| Visuals | Screenshots | **104 charts drawn and embedded where they're explained** |
| Self-testing | None | **Cheat sheet + 14 practice questions every week** |

## The journey

```mermaid
flowchart LR
    A["Course 1<br/>Supervised ML<br/>Regression + Classification"] --> B["Course 2<br/>Advanced Learning<br/>Neural nets · Trees · Advice"]
    B --> C["Course 3<br/>Unsupervised · Recommenders<br/>Reinforcement Learning"]
    style A fill:#0f62fe,color:#fff,stroke:none
    style B fill:#8a3ffc,color:#fff,stroke:none
    style C fill:#d02670,color:#fff,stroke:none
```

| # | Course | Weeks | Lectures | Status |
|---|--------|-------|----------|--------|
| 1 | Supervised Machine Learning Regression and Classification | 3 | 42 | Complete |
| 2 | Advanced Learning Algorithms | 4 | 63 | Complete |
| 3 | Unsupervised Learning Recommenders Reinforcement Learning | 3 | 46 | Notes complete |

## Proof, not promises

The code in this repo doesn't just run — it **reproduces the exact numbers from the lectures**:

| Lecture moment | What the code prints |
|---|---|
| Cost function intuition, J(w) for w = 1, 0.5, 0, -0.5 | `0.00, 0.58, 2.33, 5.25` — identical to the board |
| Coffee-roasting neural network | `z = [165, -531, 900]`, `a = [1, 0, 1]` — identical |
| Cat dataset decision tree splits | Information gains `0.28 / 0.03 / 0.12` — identical |
| Mars rover, gamma = 0.5 | `Q(4, left) = 12.50` — identical |
| Q-learning on the rover | Recovers the exact Q-table, max error `0.000` |

## How each week is organized

```
Week 01 - Introduction to Machine Learning/
├── English/     one note per lecture + cheat sheet + practice questions
├── العربي/       the same notes in Arabic, English terms kept visible
├── Charts/      figures embedded inline, right where they're explained
├── week01_code.py    verified code reproducing the lectures' results
└── make_charts.py    regenerates every chart in the week
```

1. **Read** the lecture note — English or Arabic, same content.
2. **Test** yourself with the practice questions before unfolding the answers.
3. **Run** the week's code and watch the lecture's numbers come out of your own machine.
4. **Revise** from the cheat sheet the night before an exam or an interview.

Clone it into an Obsidian vault and every link and chart renders as-is.

---

## Full index

<details>
<summary><b>Course 1 - Supervised Machine Learning Regression and Classification</b> — 42 lectures</summary>

### Week 01 - Introduction to Machine Learning — 20 lectures

- [01 - Welcome to machine learning](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/01%20-%20Welcome%20to%20machine%20learning.md)
- [02 - Applications of machine learning](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/02%20-%20Applications%20of%20machine%20learning.md)
- [03 - What is machine learning](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/03%20-%20What%20is%20machine%20learning.md)
- [04 - Supervised learning part 1](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/04%20-%20Supervised%20learning%20part%201.md)
- [05 - Supervised learning part 2](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/05%20-%20Supervised%20learning%20part%202.md)
- [06 - Unsupervised learning part 1](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/06%20-%20Unsupervised%20learning%20part%201.md)
- [07 - Unsupervised learning part 2](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/07%20-%20Unsupervised%20learning%20part%202.md)
- [08 - Jupyter Notebooks](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/08%20-%20Jupyter%20Notebooks.md)
- [09 - Linear regression model part 1](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/09%20-%20Linear%20regression%20model%20part%201.md)
- [10 - Linear regression model part 2](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/10%20-%20Linear%20regression%20model%20part%202.md)
- [11 - Cost function formula](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/11%20-%20Cost%20function%20formula.md)
- [12 - Cost function intuition](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/12%20-%20Cost%20function%20intuition.md)
- [13 - Visualizing the cost function](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/13%20-%20Visualizing%20the%20cost%20function.md)
- [14 - Visualization examples](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/14%20-%20Visualization%20examples.md)
- [15 - Gradient descent](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/15%20-%20Gradient%20descent.md)
- [16 - Implementing gradient descent](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/16%20-%20Implementing%20gradient%20descent.md)
- [17 - Gradient descent intuition](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/17%20-%20Gradient%20descent%20intuition.md)
- [18 - Learning rate](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/18%20-%20Learning%20rate.md)
- [19 - Gradient descent for linear regression](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/19%20-%20Gradient%20descent%20for%20linear%20regression.md)
- [20 - Running gradient descent](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/20%20-%20Running%20gradient%20descent.md)
- **[Cheat Sheet - Week 01](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/Cheat%20Sheet%20-%20Week%2001.md)**
- **[Practice Questions - Week 01](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2001%20-%20Introduction%20to%20Machine%20Learning/English/Practice%20Questions%20-%20Week%2001.md)**

### Week 02 - Regression with Multiple Input Variables — 14 lectures

- [01 - Multiple features](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/01%20-%20Multiple%20features.md)
- [02 - Vectorization part 1](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/02%20-%20Vectorization%20part%201.md)
- [03 - Vectorization part 2](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/03%20-%20Vectorization%20part%202.md)
- [04 - Gradient descent for multiple linear regression](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/04%20-%20Gradient%20descent%20for%20multiple%20linear%20regression.md)
- [05 - Feature scaling part 1](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/05%20-%20Feature%20scaling%20part%201.md)
- [06 - Feature scaling part 2](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/06%20-%20Feature%20scaling%20part%202.md)
- [07 - Checking gradient descent for convergence](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/07%20-%20Checking%20gradient%20descent%20for%20convergence.md)
- [08 - Choosing the learning rate](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/08%20-%20Choosing%20the%20learning%20rate.md)
- [09 - Feature engineering](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/09%20-%20Feature%20engineering.md)
- [10 - Polynomial regression](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/10%20-%20Polynomial%20regression.md)
- [11 - The problem of overfitting](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/11%20-%20The%20problem%20of%20overfitting.md)
- [12 - Addressing overfitting](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/12%20-%20Addressing%20overfitting.md)
- [13 - Cost function with regularization](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/13%20-%20Cost%20function%20with%20regularization.md)
- [14 - Regularized linear regression](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/14%20-%20Regularized%20linear%20regression.md)
- **[Cheat Sheet - Week 02](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/Cheat%20Sheet%20-%20Week%2002.md)**
- **[Practice Questions - Week 02](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2002%20-%20Regression%20with%20Multiple%20Input%20Variables/English/Practice%20Questions%20-%20Week%2002.md)**

### Week 03 - Classification — 8 lectures

- [01 - Motivations](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2003%20-%20Classification/English/01%20-%20Motivations.md)
- [02 - Logistic regression](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2003%20-%20Classification/English/02%20-%20Logistic%20regression.md)
- [03 - Decision boundary](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2003%20-%20Classification/English/03%20-%20Decision%20boundary.md)
- [04 - Cost function for logistic regression](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2003%20-%20Classification/English/04%20-%20Cost%20function%20for%20logistic%20regression.md)
- [05 - Simplified Cost Function for Logistic Regression](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2003%20-%20Classification/English/05%20-%20Simplified%20Cost%20Function%20for%20Logistic%20Regression.md)
- [06 - Gradient Descent Implementation](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2003%20-%20Classification/English/06%20-%20Gradient%20Descent%20Implementation.md)
- [07 - Regularized logistic regression](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2003%20-%20Classification/English/07%20-%20Regularized%20logistic%20regression.md)
- [08 - Andrew Ng and Fei-Fei Li on Human-Centered AI](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2003%20-%20Classification/English/08%20-%20Andrew%20Ng%20and%20Fei-Fei%20Li%20on%20Human-Centered%20AI.md)
- **[Cheat Sheet - Week 03](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2003%20-%20Classification/English/Cheat%20Sheet%20-%20Week%2003.md)**
- **[Practice Questions - Week 03](Course%201%20-%20Supervised%20Machine%20Learning%20Regression%20and%20Classification/Week%2003%20-%20Classification/English/Practice%20Questions%20-%20Week%2003.md)**

</details>

<details>
<summary><b>Course 2 - Advanced Learning Algorithms</b> — 63 lectures</summary>

### Week 01 - Neural Networks — 17 lectures

- [01 - Welcome](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/01%20-%20Welcome.md)
- [02 - Neurons and the brain](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/02%20-%20Neurons%20and%20the%20brain.md)
- [03 - Demand Prediction](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/03%20-%20Demand%20Prediction.md)
- [04 - Example Recognizing Images](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/04%20-%20Example%20Recognizing%20Images.md)
- [05 - Neural network layer](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/05%20-%20Neural%20network%20layer.md)
- [06 - More complex neural networks](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/06%20-%20More%20complex%20neural%20networks.md)
- [07 - Inference making predictions (forward propagation)](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/07%20-%20Inference%20making%20predictions%20%28forward%20propagation%29.md)
- [08 - Inference in Code](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/08%20-%20Inference%20in%20Code.md)
- [09 - Data in TensorFlow](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/09%20-%20Data%20in%20TensorFlow.md)
- [10 - Building a neural network](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/10%20-%20Building%20a%20neural%20network.md)
- [11 - Forward prop in a single layer](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/11%20-%20Forward%20prop%20in%20a%20single%20layer.md)
- [12 - General implementation of forward propagation](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/12%20-%20General%20implementation%20of%20forward%20propagation.md)
- [13 - Is there a path to AGI](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/13%20-%20Is%20there%20a%20path%20to%20AGI.md)
- [14 - How neural networks are implemented efficiently](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/14%20-%20How%20neural%20networks%20are%20implemented%20efficiently.md)
- [15 - Matrix multiplication](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/15%20-%20Matrix%20multiplication.md)
- [16 - Matrix multiplication rules](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/16%20-%20Matrix%20multiplication%20rules.md)
- [17 - Matrix multiplication code](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/17%20-%20Matrix%20multiplication%20code.md)
- **[Cheat Sheet - Week 01](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/Cheat%20Sheet%20-%20Week%2001.md)**
- **[Practice Questions - Week 01](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2001%20-%20Neural%20Networks/English/Practice%20Questions%20-%20Week%2001.md)**

### Week 02 - Neural Network Training — 15 lectures

- [01 - TensorFlow implementation](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/01%20-%20TensorFlow%20implementation.md)
- [02 - Training Details](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/02%20-%20Training%20Details.md)
- [03 - Alternatives to the sigmoid activation](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/03%20-%20Alternatives%20to%20the%20sigmoid%20activation.md)
- [04 - Choosing activation functions](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/04%20-%20Choosing%20activation%20functions.md)
- [05 - Why do we need activation functions](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/05%20-%20Why%20do%20we%20need%20activation%20functions.md)
- [06 - Multiclass](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/06%20-%20Multiclass.md)
- [07 - Softmax](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/07%20-%20Softmax.md)
- [08 - Neural Network with Softmax output](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/08%20-%20Neural%20Network%20with%20Softmax%20output.md)
- [09 - Improved implementation of softmax](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/09%20-%20Improved%20implementation%20of%20softmax.md)
- [10 - Classification with multiple outputs](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/10%20-%20Classification%20with%20multiple%20outputs.md)
- [11 - Advanced Optimization](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/11%20-%20Advanced%20Optimization.md)
- [12 - Additional Layer Types](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/12%20-%20Additional%20Layer%20Types.md)
- [13 - What is a derivative](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/13%20-%20What%20is%20a%20derivative.md)
- [14 - Computation graph](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/14%20-%20Computation%20graph.md)
- [15 - Larger neural network example](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/15%20-%20Larger%20neural%20network%20example.md)
- **[Cheat Sheet - Week 02](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/Cheat%20Sheet%20-%20Week%2002.md)**
- **[Practice Questions - Week 02](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2002%20-%20Neural%20Network%20Training/English/Practice%20Questions%20-%20Week%2002.md)**

### Week 03 - Advice for Applying Machine Learning — 17 lectures

- [01 - Deciding what to try next](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/01%20-%20Deciding%20what%20to%20try%20next.md)
- [02 - Evaluating a model](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/02%20-%20Evaluating%20a%20model.md)
- [03 - Model selection and training cross validation test sets](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/03%20-%20Model%20selection%20and%20training%20cross%20validation%20test%20sets.md)
- [04 - Diagnosing bias and variance](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/04%20-%20Diagnosing%20bias%20and%20variance.md)
- [05 - Regularization and bias variance](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/05%20-%20Regularization%20and%20bias%20variance.md)
- [06 - Establishing a baseline level of performance](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/06%20-%20Establishing%20a%20baseline%20level%20of%20performance.md)
- [07 - Learning curves](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/07%20-%20Learning%20curves.md)
- [08 - Deciding what to try next revisited](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/08%20-%20Deciding%20what%20to%20try%20next%20revisited.md)
- [09 - Bias variance and neural networks](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/09%20-%20Bias%20variance%20and%20neural%20networks.md)
- [10 - Iterative loop of ML development](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/10%20-%20Iterative%20loop%20of%20ML%20development.md)
- [11 - Error analysis](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/11%20-%20Error%20analysis.md)
- [12 - Adding data](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/12%20-%20Adding%20data.md)
- [13 - Transfer learning using data from a different task](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/13%20-%20Transfer%20learning%20using%20data%20from%20a%20different%20task.md)
- [14 - Full cycle of a machine learning project](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/14%20-%20Full%20cycle%20of%20a%20machine%20learning%20project.md)
- [15 - Fairness bias and ethics](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/15%20-%20Fairness%20bias%20and%20ethics.md)
- [16 - Error metrics for skewed datasets](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/16%20-%20Error%20metrics%20for%20skewed%20datasets.md)
- [17 - Trading off precision and recall](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/17%20-%20Trading%20off%20precision%20and%20recall.md)
- **[Cheat Sheet - Week 03](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/Cheat%20Sheet%20-%20Week%2003.md)**
- **[Practice Questions - Week 03](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2003%20-%20Advice%20for%20Applying%20Machine%20Learning/English/Practice%20Questions%20-%20Week%2003.md)**

### Week 04 - Decision Trees — 14 lectures

- [01 - Decision tree model](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/01%20-%20Decision%20tree%20model.md)
- [02 - Learning Process](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/02%20-%20Learning%20Process.md)
- [03 - Measuring purity](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/03%20-%20Measuring%20purity.md)
- [04 - Choosing a split Information Gain](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/04%20-%20Choosing%20a%20split%20Information%20Gain.md)
- [05 - Putting it together](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/05%20-%20Putting%20it%20together.md)
- [06 - Using one-hot encoding of categorical features](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/06%20-%20Using%20one-hot%20encoding%20of%20categorical%20features.md)
- [07 - Continuous valued features](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/07%20-%20Continuous%20valued%20features.md)
- [08 - Regression Trees](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/08%20-%20Regression%20Trees.md)
- [09 - Using multiple decision trees](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/09%20-%20Using%20multiple%20decision%20trees.md)
- [10 - Sampling with replacement](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/10%20-%20Sampling%20with%20replacement.md)
- [11 - Random forest algorithm](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/11%20-%20Random%20forest%20algorithm.md)
- [12 - XGBoost](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/12%20-%20XGBoost.md)
- [13 - When to use decision trees](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/13%20-%20When%20to%20use%20decision%20trees.md)
- [14 - Andrew Ng and Chris Manning on Natural Language Processing](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/14%20-%20Andrew%20Ng%20and%20Chris%20Manning%20on%20Natural%20Language%20Processing.md)
- **[Cheat Sheet - Week 04](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/Cheat%20Sheet%20-%20Week%2004.md)**
- **[Practice Questions - Week 04](Course%202%20-%20Advanced%20Learning%20Algorithms/Week%2004%20-%20Decision%20Trees/English/Practice%20Questions%20-%20Week%2004.md)**

</details>

<details>
<summary><b>Course 3 - Unsupervised Learning Recommenders Reinforcement Learning</b> — 46 lectures</summary>

### Week 01 - Unsupervised Learning — 13 lectures

- [01 - Welcome](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/01%20-%20Welcome.md)
- [02 - What is clustering](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/02%20-%20What%20is%20clustering.md)
- [03 - K-means intuition](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/03%20-%20K-means%20intuition.md)
- [04 - K-means algorithm](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/04%20-%20K-means%20algorithm.md)
- [05 - Optimization objective](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/05%20-%20Optimization%20objective.md)
- [06 - Initializing K-means](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/06%20-%20Initializing%20K-means.md)
- [07 - Choosing the number of clusters](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/07%20-%20Choosing%20the%20number%20of%20clusters.md)
- [08 - Finding unusual events](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/08%20-%20Finding%20unusual%20events.md)
- [09 - Gaussian normal distribution](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/09%20-%20Gaussian%20normal%20distribution.md)
- [10 - Anomaly detection algorithm](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/10%20-%20Anomaly%20detection%20algorithm.md)
- [11 - Developing and evaluating an anomaly detection system](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/11%20-%20Developing%20and%20evaluating%20an%20anomaly%20detection%20system.md)
- [12 - Anomaly detection vs supervised learning](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/12%20-%20Anomaly%20detection%20vs%20supervised%20learning.md)
- [13 - Choosing what features to use](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/13%20-%20Choosing%20what%20features%20to%20use.md)
- **[Cheat Sheet - Week 01](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/Cheat%20Sheet%20-%20Week%2001.md)**
- **[Practice Questions - Week 01](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2001%20-%20Unsupervised%20Learning/English/Practice%20Questions%20-%20Week%2001.md)**

### Week 02 - Recommender Systems — 15 lectures

- [01 - Making recommendations](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/01%20-%20Making%20recommendations.md)
- [02 - Using per-item features](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/02%20-%20Using%20per-item%20features.md)
- [03 - Collaborative filtering algorithm](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/03%20-%20Collaborative%20filtering%20algorithm.md)
- [04 - Binary labels favs likes and clicks](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/04%20-%20Binary%20labels%20favs%20likes%20and%20clicks.md)
- [05 - Mean normalization](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/05%20-%20Mean%20normalization.md)
- [06 - TensorFlow implementation of collaborative filtering](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/06%20-%20TensorFlow%20implementation%20of%20collaborative%20filtering.md)
- [07 - Finding related items](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/07%20-%20Finding%20related%20items.md)
- [08 - Collaborative filtering vs Content-based filtering](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/08%20-%20Collaborative%20filtering%20vs%20Content-based%20filtering.md)
- [09 - Deep learning for content-based filtering](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/09%20-%20Deep%20learning%20for%20content-based%20filtering.md)
- [10 - Recommending from a large catalogue](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/10%20-%20Recommending%20from%20a%20large%20catalogue.md)
- [11 - Ethical use of recommender systems](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/11%20-%20Ethical%20use%20of%20recommender%20systems.md)
- [12 - TensorFlow implementation of content-based filtering](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/12%20-%20TensorFlow%20implementation%20of%20content-based%20filtering.md)
- [13 - Reducing the number of features](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/13%20-%20Reducing%20the%20number%20of%20features.md)
- [14 - PCA algorithm](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/14%20-%20PCA%20algorithm.md)
- [15 - PCA in code](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/15%20-%20PCA%20in%20code.md)
- **[Cheat Sheet - Week 02](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/Cheat%20Sheet%20-%20Week%2002.md)**
- **[Practice Questions - Week 02](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2002%20-%20Recommender%20Systems/English/Practice%20Questions%20-%20Week%2002.md)**

### Week 03 - Reinforcement Learning — 18 lectures

- [01 - What is Reinforcement Learning](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/01%20-%20What%20is%20Reinforcement%20Learning.md)
- [02 - Mars rover example](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/02%20-%20Mars%20rover%20example.md)
- [03 - The Return in reinforcement learning](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/03%20-%20The%20Return%20in%20reinforcement%20learning.md)
- [04 - Making decisions Policies in reinforcement learning](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/04%20-%20Making%20decisions%20Policies%20in%20reinforcement%20learning.md)
- [05 - Review of key concepts](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/05%20-%20Review%20of%20key%20concepts.md)
- [06 - State-action value function definition](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/06%20-%20State-action%20value%20function%20definition.md)
- [07 - State-action value function example](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/07%20-%20State-action%20value%20function%20example.md)
- [08 - Bellman Equation](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/08%20-%20Bellman%20Equation.md)
- [09 - Random stochastic environment](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/09%20-%20Random%20stochastic%20environment.md)
- [10 - Example of continuous state space applications](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/10%20-%20Example%20of%20continuous%20state%20space%20applications.md)
- [11 - Lunar lander](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/11%20-%20Lunar%20lander.md)
- [12 - Learning the state-value function](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/12%20-%20Learning%20the%20state-value%20function.md)
- [13 - Algorithm refinement Improved neural network architecture](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/13%20-%20Algorithm%20refinement%20Improved%20neural%20network%20architecture.md)
- [14 - Algorithm refinement epsilon-greedy policy](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/14%20-%20Algorithm%20refinement%20epsilon-greedy%20policy.md)
- [15 - Algorithm refinement Mini-batch and soft updates](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/15%20-%20Algorithm%20refinement%20Mini-batch%20and%20soft%20updates.md)
- [16 - The state of reinforcement learning](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/16%20-%20The%20state%20of%20reinforcement%20learning.md)
- [17 - Summary and thank you](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/17%20-%20Summary%20and%20thank%20you.md)
- [18 - Andrew Ng and Chelsea Finn on AI and Robotics](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/18%20-%20Andrew%20Ng%20and%20Chelsea%20Finn%20on%20AI%20and%20Robotics.md)
- **[Cheat Sheet - Week 03](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/Cheat%20Sheet%20-%20Week%2003.md)**
- **[Practice Questions - Week 03](Course%203%20-%20Unsupervised%20Learning%20Recommenders%20Reinforcement%20Learning/Week%2003%20-%20Reinforcement%20Learning/English/Practice%20Questions%20-%20Week%2003.md)**

</details>

---

## Running the code

Every week has a `weekXX_code.py` with the verified examples behind the notes, plus a `make_charts.py` that regenerates that week's charts. Install the dependencies once, then run any file:

```bash
pip install -r requirements.txt
python "path/to/week01_code.py"
```

A GitHub Actions workflow runs every week code file on each push, so the numbers in the notes stay checked against code that actually runs.

---

## Disclaimer

These are personal study summaries written in my own words while taking the specialization. They are not affiliated with or endorsed by DeepLearning.AI, Stanford University, Andrew Ng, or Coursera, and they contain no course transcripts or course materials. For the original program, see the [Machine Learning Specialization on Coursera](https://www.coursera.org/specializations/machine-learning-introduction).

## License

Notes, code, and charts are licensed under [CC BY 4.0](LICENSE) — share and adapt with credit.

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:d02670,50:8a3ffc,100:0f62fe&height=120&section=footer" width="100%"/>

</div>
