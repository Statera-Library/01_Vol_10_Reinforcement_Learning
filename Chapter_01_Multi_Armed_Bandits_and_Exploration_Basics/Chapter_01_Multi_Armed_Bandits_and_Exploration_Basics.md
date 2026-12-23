**Volume 10. Reinforcement Learning**


# 01. Multi Armed Bandits and Exploration Basics

## 01.00 Introduction to Sequential Decision Making

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

Sequential decision making is a fundamental concept in artificial intelligence that describes how an intelligent agent selects actions over time to achieve a particular objective. Unlike conventional prediction tasks, sequential decision problems require the agent to interact with an environment, observe the consequences of its actions, and improve subsequent decisions through accumulated experience. Intelligence emerges from this continuous interaction process.

In supervised learning, a model typically learns from predefined input-output pairs, while unsupervised learning discovers underlying structures within unlabeled data. Reinforcement learning introduces a different learning paradigm in which an agent receives evaluative feedback rather than explicit instructions about correct actions. The agent must independently discover effective behavior through experimentation, observation, and adaptation.

A sequential decision-making system consists of an agent, an environment, a set of available actions, and a reward mechanism. At each decision step, the agent selects an action according to its current knowledge or decision strategy. The environment responds by generating an outcome and providing a reward. In more general reinforcement learning problems, the selected action may also influence the subsequent state of the environment.

The primary objective of sequential decision making is to maximize the expected cumulative reward over a specified decision horizon. An action that produces the highest immediate reward is not necessarily the best choice over an extended period. Intelligent agents must therefore consider both the immediate benefits of their decisions and their potential contributions to future performance, knowledge acquisition, and long-term objectives.

Uncertainty is an essential characteristic of sequential decision problems. The consequences of an action may not be completely predictable, and identical actions can produce different outcomes under similar conditions. Reward distributions provide a mathematical representation of this uncertainty. By repeatedly interacting with the environment, an agent can estimate expected rewards and gradually improve the reliability of its decisions.

One of the most important challenges in reinforcement learning is the exploration-exploitation dilemma. Exploration involves selecting unfamiliar or insufficiently investigated actions to acquire additional information. Exploitation involves selecting actions that currently appear to provide the greatest expected reward. An effective learning strategy must balance these competing objectives to achieve satisfactory cumulative performance.

Excessive exploration can reduce operational efficiency because the agent repeatedly investigates actions that may provide inferior outcomes. Conversely, excessive exploitation can prevent the discovery of better alternatives and cause the agent to remain committed to suboptimal decisions. The appropriate balance depends on environmental uncertainty, available interaction opportunities, reward variability, and the overall decision horizon.

The multi-armed bandit problem provides a simplified mathematical framework for studying sequential decision making. An agent repeatedly selects one action from a finite collection of alternatives, each associated with an initially unknown reward distribution. Unlike a general reinforcement learning environment, the classical stationary bandit problem does not involve action-dependent state transitions, allowing exploration to be studied independently.

Action-value estimation is a fundamental mechanism for learning within bandit environments. Each available action is associated with an estimated value representing its expected reward. These estimates can be updated incrementally whenever new observations become available. As the number of interactions increases, sufficiently sampled action-value estimates generally become more reliable under appropriate statistical assumptions.

The quality of sequential decision-making strategies can be evaluated using cumulative reward, average reward, optimal action selection frequency, and regret. Regret measures the performance difference between the learning agent and a reference strategy that knows the optimal action in advance. Minimizing expected cumulative regret requires the agent to acquire useful information while limiting the frequency of inferior decisions.

Different exploration strategies address uncertainty through distinct mathematical mechanisms. Greedy methods prioritize actions with the highest estimated values, while epsilon-greedy methods introduce controlled random exploration. Softmax and Boltzmann strategies assign selection probabilities according to estimated action values, whereas gradient bandits directly optimize parameterized action preferences using observed reward feedback.

Upper Confidence Bound methods incorporate statistical uncertainty into action selection by assigning exploration bonuses to insufficiently sampled alternatives. Thompson Sampling applies Bayesian reasoning by sampling from posterior distributions over uncertain reward parameters. These approaches provide more structured exploration mechanisms than uniform random selection, although their effectiveness depends on the underlying assumptions and problem characteristics.

Brute-force search represents another approach to decision optimization by systematically examining candidate solutions. Although exhaustive evaluation can identify optimal solutions in sufficiently small and fully evaluable search spaces, its computational requirements increase rapidly with problem complexity. Furthermore, uncertain reward distributions may require repeated sampling, making exhaustive evaluation impractical under limited interaction budgets.

Sequential decision making becomes more complex when actions influence future environmental conditions. In robotic navigation, for example, a movement changes the robot\'s position and consequently affects its available actions, collision risks, and future rewards. Such problems require a framework that explicitly represents states, actions, transition probabilities, and rewards, leading to the formulation of Markov Decision Processes.

Practical applications of sequential decision making include recommendation systems, industrial process optimization, autonomous robotics, resource allocation, and adaptive control. These applications often require decisions under incomplete information and operational constraints. In physical environments, exploration must additionally respect safety requirements, equipment limitations, energy consumption, and the potential consequences of unsuccessful actions.

The study of sequential decision making establishes the conceptual foundation for classical reinforcement learning. Beginning with multi-armed bandits allows learners to investigate reward estimation, uncertainty, regret, and exploration without introducing complex state dynamics. These principles subsequently extend to Markov Decision Processes, Bellman equations, dynamic programming, Monte Carlo methods, and temporal difference learning.

순차적 의사결정(Sequential Decision Making)은 지능형 에이전트(Intelligent Agent)가 특정 목표를 달성하기 위해 시간의 흐름에 따라 행동을 선택하는 과정을 설명하는 인공지능(Artificial Intelligence)의 기본 개념이다. 기존의 예측 작업(Prediction Task)과 달리 순차적 의사결정 문제에서는 에이전트가 환경과 상호작용하고, 자신의 행동에 따른 결과를 관찰하며, 축적된 경험을 통해 이후의 의사결정을 개선해야 한다. 지능은 이러한 지속적인 상호작용 과정(Interaction Process)을 통해 형성된다.

지도학습(Supervised Learning)에서는 일반적으로 모델이 사전에 정의된 입력-출력 쌍(Input-Output Pair)을 통해 학습하는 반면, 비지도학습(Unsupervised Learning)은 레이블이 없는 데이터에서 내재된 구조를 발견한다. 강화학습(Reinforcement Learning)은 올바른 행동에 대한 명시적인 지시 대신 평가적 피드백(Evaluative Feedback)을 제공받는 새로운 학습 패러다임(Learning Paradigm)을 도입한다. 에이전트는 실험(Experimentation), 관찰(Observation), 적응(Adaptation)을 통해 효과적인 행동을 스스로 발견해야 한다.

순차적 의사결정 시스템(Sequential Decision-Making System)은 에이전트(Agent), 환경(Environment), 사용 가능한 행동 집합(Action Set), 보상 메커니즘(Reward Mechanism)으로 구성된다. 각 의사결정 단계(Decision Step)에서 에이전트는 현재의 지식이나 의사결정 전략에 따라 행동을 선택한다. 환경은 결과를 생성하고 보상을 제공함으로써 이에 반응한다. 보다 일반적인 강화학습 문제에서는 선택된 행동이 환경의 다음 상태(Subsequent State)에도 영향을 미칠 수 있다.

순차적 의사결정의 주요 목적은 지정된 의사결정 기간(Decision Horizon) 동안 기대 누적 보상(Expected Cumulative Reward)을 최대화하는 것이다. 가장 높은 즉각적 보상(Immediate Reward)을 제공하는 행동이 반드시 장기간에 걸쳐 최선의 선택이 되는 것은 아니다. 따라서 지능형 에이전트는 의사결정의 즉각적인 이점뿐만 아니라 미래 성능(Future Performance), 지식 획득(Knowledge Acquisition), 장기적 목표(Long-Term Objective)에 대한 잠재적 기여도 함께 고려해야 한다.

불확실성(Uncertainty)은 순차적 의사결정 문제의 핵심적인 특성이다. 행동의 결과는 완벽하게 예측할 수 없으며, 유사한 조건에서 동일한 행동을 수행하더라도 서로 다른 결과가 발생할 수 있다. 보상 분포(Reward Distribution)는 이러한 불확실성을 수학적으로 표현하는 방법을 제공한다. 에이전트는 환경과 반복적으로 상호작용함으로써 기대 보상(Expected Reward)을 추정하고 의사결정의 신뢰성(Reliability)을 점진적으로 향상시킬 수 있다.

강화학습에서 가장 중요한 과제 중 하나는 탐색-활용 딜레마(Exploration-Exploitation Dilemma)이다. 탐색(Exploration)은 추가적인 정보를 획득하기 위해 익숙하지 않거나 충분히 조사되지 않은 행동을 선택하는 과정이다. 활용(Exploitation)은 현재 가장 높은 기대 보상을 제공할 것으로 판단되는 행동을 선택하는 과정이다. 효과적인 학습 전략(Learning Strategy)은 만족스러운 누적 성능(Cumulative Performance)을 달성하기 위해 이러한 상충되는 두 가지 목표 사이의 균형을 유지해야 한다.

과도한 탐색(Excessive Exploration)은 에이전트가 상대적으로 낮은 성과를 제공할 수 있는 행동을 반복적으로 조사하기 때문에 운영 효율성(Operational Efficiency)을 저하시킬 수 있다. 반대로 과도한 활용(Excessive Exploitation)은 더 나은 대안의 발견을 방해하고 에이전트가 차선의 의사결정(Suboptimal Decision)에 고착되도록 만들 수 있다. 적절한 균형은 환경의 불확실성(Environmental Uncertainty), 사용 가능한 상호작용 기회, 보상 변동성(Reward Variability), 전체 의사결정 기간에 따라 달라진다.

다중 무장 밴딧 문제(Multi-Armed Bandit Problem)는 순차적 의사결정을 연구하기 위한 단순화된 수학적 프레임워크(Mathematical Framework)를 제공한다. 에이전트는 유한한 행동 대안 중 하나를 반복적으로 선택하며, 각 행동은 초기에 알려지지 않은 보상 분포와 연결되어 있다. 일반적인 강화학습 환경과 달리 고전적인 정상 밴딧 문제(Stationary Bandit Problem)는 행동에 의존하는 상태 전이(Action-Dependent State Transition)를 포함하지 않으므로 탐색 문제를 독립적으로 연구할 수 있다.

행동 가치 추정(Action-Value Estimation)은 밴딧 환경(Bandit Environment)에서 학습을 수행하기 위한 기본적인 메커니즘이다. 사용 가능한 각 행동에는 해당 행동의 기대 보상을 나타내는 추정 가치(Estimated Value)가 할당된다. 새로운 관측값(Observation)이 확보될 때마다 이러한 추정값을 점진적으로 갱신할 수 있다. 적절한 통계적 가정(Statistical Assumption)하에서 상호작용 횟수가 증가하면 충분히 표본이 수집된 행동의 가치 추정값은 일반적으로 더욱 높은 신뢰성을 확보하게 된다.

순차적 의사결정 전략의 품질은 누적 보상(Cumulative Reward), 평균 보상(Average Reward), 최적 행동 선택 빈도(Optimal Action Selection Frequency), 후회값(Regret) 등을 사용하여 평가할 수 있다. 후회값은 학습 에이전트(Learning Agent)와 최적 행동을 사전에 알고 있는 기준 전략(Reference Strategy) 사이의 성능 차이를 측정한다. 기대 누적 후회값(Expected Cumulative Regret)을 최소화하려면 에이전트가 유용한 정보를 획득하는 동시에 열등한 행동의 선택 빈도를 제한해야 한다.

다양한 탐색 전략(Exploration Strategy)은 서로 다른 수학적 메커니즘을 통해 불확실성을 해결한다. 탐욕적 방법(Greedy Method)은 가장 높은 추정 가치를 가진 행동을 우선적으로 선택하는 반면, 엡실론 탐욕적 방법(Epsilon-Greedy Method)은 제어된 무작위 탐색(Controlled Random Exploration)을 도입한다. 소프트맥스(Softmax)와 볼츠만(Boltzmann) 전략은 추정된 행동 가치에 따라 선택 확률을 할당하며, 경사 밴딧(Gradient Bandit)은 관측된 보상 피드백을 사용하여 매개변수화된 행동 선호도(Parameterized Action Preference)를 직접 최적화한다.

상한 신뢰구간(Upper Confidence Bound, UCB) 방법은 충분히 표본이 수집되지 않은 행동 대안에 탐색 보너스(Exploration Bonus)를 할당함으로써 통계적 불확실성(Statistical Uncertainty)을 행동 선택 과정에 반영한다. 톰슨 샘플링(Thompson Sampling)은 불확실한 보상 매개변수의 사후 분포(Posterior Distribution)에서 표본을 추출하는 베이지안 추론(Bayesian Reasoning)을 적용한다. 이러한 접근법은 균등 무작위 선택(Uniform Random Selection)보다 체계적인 탐색 메커니즘을 제공하지만, 그 효과는 기본 가정과 문제의 특성에 따라 달라진다.

완전 탐색(Brute-Force Search)은 후보 해법(Candidate Solution)을 체계적으로 조사하는 또 다른 의사결정 최적화(Decision Optimization) 접근법이다. 전수 평가(Exhaustive Evaluation)는 충분히 작고 모든 후보를 평가할 수 있는 탐색 공간(Search Space)에서 최적해(Optimal Solution)를 식별할 수 있지만, 문제의 복잡성이 증가함에 따라 계산 요구량(Computational Requirement)이 급격하게 증가한다. 또한 불확실한 보상 분포는 반복적인 표본 추출을 요구할 수 있으므로 제한된 상호작용 예산(Interaction Budget)에서는 완전 탐색이 비현실적일 수 있다.

행동이 미래의 환경 조건(Environmental Condition)에 영향을 미치는 경우 순차적 의사결정은 더욱 복잡해진다. 예를 들어 로봇 내비게이션(Robotic Navigation)에서는 이동 행동이 로봇의 위치를 변화시키며, 결과적으로 사용 가능한 행동, 충돌 위험(Collision Risk), 미래 보상(Future Reward)에 영향을 미친다. 이러한 문제에는 상태(State), 행동(Action), 전이 확률(Transition Probability), 보상(Reward)을 명시적으로 표현하는 프레임워크가 필요하며, 이는 마르코프 의사결정 과정(Markov Decision Process, MDP)의 정립으로 이어진다.

순차적 의사결정의 실제 응용 분야에는 추천 시스템(Recommendation System), 산업 공정 최적화(Industrial Process Optimization), 자율 로봇(Autonomous Robotics), 자원 할당(Resource Allocation), 적응 제어(Adaptive Control) 등이 포함된다. 이러한 응용 분야에서는 불완전한 정보(Incomplete Information)와 운영 제약조건(Operational Constraint)하에서 의사결정을 수행해야 하는 경우가 많다. 물리적 환경(Physical Environment)에서의 탐색은 안전 요구사항(Safety Requirement), 장비의 한계, 에너지 소비(Energy Consumption), 실패한 행동의 잠재적 결과까지 추가적으로 고려해야 한다.

순차적 의사결정에 대한 연구는 고전적 강화학습(Classical Reinforcement Learning)의 개념적 기반(Conceptual Foundation)을 확립한다. 다중 무장 밴딧(Multi-Armed Bandit)에서 시작하면 복잡한 상태 동역학(State Dynamics)을 도입하지 않고도 보상 추정(Reward Estimation), 불확실성(Uncertainty), 후회값(Regret), 탐색(Exploration)을 체계적으로 연구할 수 있다. 이러한 기본 원리는 이후 마르코프 의사결정 과정(Markov Decision Process), 벨만 방정식(Bellman Equation), 동적 계획법(Dynamic Programming), 몬테카를로 방법(Monte Carlo Method), 시간차 학습(Temporal Difference Learning)으로 확장된다.

## 01.01 The Bandit Problem

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

The multi-armed bandit problem is a fundamental mathematical framework for investigating sequential decision making under uncertainty. An agent repeatedly selects one action from a finite set of alternatives, commonly referred to as arms. Each arm generates rewards according to an initially unknown probability distribution. The objective is to maximize the expected cumulative reward by identifying and selecting advantageous actions through repeated interactions.

The terminology originates from the traditional one-armed bandit, a gambling machine operated by pulling a lever. In the multi-armed formulation, several independent alternatives are available, each offering different reward characteristics. The agent cannot directly observe the underlying reward distributions and must discover their properties through experimentation. This simplified framework captures the essential challenges of learning from incomplete information.

At each discrete time step, the agent selects an action and receives a numerical reward associated with that selection. Only the reward generated by the selected action is observed, while the potential rewards of unselected actions remain unknown. This limited feedback mechanism, known as bandit feedback, distinguishes the problem from full-information learning, where the outcomes of all available alternatives may be accessible.

Unlike general reinforcement learning problems, the classical stationary bandit problem does not involve action-dependent state transitions. Selecting an action does not change the underlying reward distributions or determine a new environmental state. Nevertheless, each observation influences the agent\'s internal knowledge and subsequent decisions. This separation allows researchers to investigate exploration and exploitation without introducing complex environmental dynamics.

Reward distributions describe the probabilistic mechanisms through which individual actions generate numerical outcomes. Each arm is characterized by a probability distribution with statistical properties such as its expected value and variance. The expected reward represents the long-term average outcome associated with repeated selections of an action, while the variance describes the degree of uncertainty surrounding individual reward observations.

Different probability distributions can represent different types of reward-generating environments. Bernoulli distributions describe binary outcomes such as success or failure, while Gaussian distributions represent continuous rewards with specified means and variances. Other distributions may be appropriate when rewards exhibit asymmetric behavior, bounded outcomes, or unusual variability. The distributional assumptions influence the design of learning strategies.

The true action value is defined as the expected reward obtained when a particular action is selected. Because this value is generally unknown, the agent constructs an estimated action value using previously observed rewards. The sample-average method estimates this quantity by dividing the accumulated rewards associated with an action by its selection count. Incremental updates allow these estimates to be maintained without storing every historical observation.

In stationary bandit environments, the reward distribution associated with each action remains unchanged throughout the interaction process. Consequently, sufficiently sampled action-value estimates can converge toward their true expected values under appropriate statistical assumptions. Nonstationary bandits introduce additional complexity because reward distributions may change over time, requiring learning mechanisms that emphasize recent observations.

Reward variability can significantly influence the difficulty of identifying the optimal action. An action with a relatively low expected reward may occasionally produce exceptionally high outcomes, while an optimal action may initially generate disappointing observations. Reliable action selection therefore requires distinguishing temporary statistical fluctuations from genuine differences in expected rewards through sufficiently informative sampling.

Regret provides a quantitative measure of the performance lost because the agent lacks complete knowledge of the reward distributions. The optimal action is defined as an action possessing the highest true expected reward. At each decision step, the difference between this optimal expected reward and the expected reward of the selected action represents the instantaneous pseudo-regret associated with the agent\'s decision.

Cumulative pseudo-regret is obtained by summing these expected reward differences across the entire decision horizon. Its expectation over the agent\'s action-selection process measures the average performance loss relative to a reference strategy that always selects an optimal action. Unlike comparisons based solely on realized rewards, this formulation separates decision quality from random fluctuations in individual reward observations.

Regret analysis reveals the fundamental cost of exploration. Selecting an uncertain action may produce an immediate performance loss, but the information acquired can improve future decisions and reduce subsequent regret. Effective bandit algorithms attempt to minimize long-term cumulative regret rather than simply maximizing immediate rewards. Sublinear expected regret indicates that the average performance loss per decision approaches zero over time.

The 10-armed testbed provides a standardized experimental environment for evaluating and comparing bandit algorithms. In a common formulation, ten actions are available, and their true action values are independently sampled from a standard Gaussian distribution with a mean of zero and a variance of one. These values remain fixed throughout an individual stationary experiment but are regenerated when a new independent bandit problem is created.

Whenever the agent selects an action, the environment generates a reward from a Gaussian distribution centered on that action\'s true value, typically with unit variance. The agent does not have access to the true action values and must estimate them from observed rewards. Repeating experiments across many independently generated bandit problems reduces the influence of individual random outcomes and supports statistically meaningful comparisons.

Experimental performance is commonly evaluated using average reward, optimal action selection percentage, and cumulative regret. Average reward indicates the effectiveness of the learning strategy at each interaction step, while optimal action selection percentage measures how frequently the agent identifies and selects a genuinely optimal action. Cumulative regret provides an additional perspective on the long-term cost of imperfect decisions.

A reproducible implementation of the 10-armed testbed should separate environment initialization, reward generation, action selection, action-value estimation, and performance evaluation. Random seed management, consistent interaction budgets, and equivalent experimental conditions are essential for fair comparisons. This framework establishes a practical foundation for evaluating greedy methods, epsilon-greedy exploration, gradient bandits, Upper Confidence Bound methods, and Thompson Sampling.

다중 무장 밴딧 문제(Multi-Armed Bandit Problem)는 불확실성(Uncertainty)하에서 순차적 의사결정(Sequential Decision Making)을 연구하기 위한 기본적인 수학적 프레임워크(Mathematical Framework)이다. 에이전트(Agent)는 일반적으로 팔(Arm)이라고 불리는 유한한 대안 집합에서 하나의 행동을 반복적으로 선택한다. 각 팔은 초기에 알려지지 않은 확률 분포(Probability Distribution)에 따라 보상을 생성한다. 목표는 반복적인 상호작용을 통해 유리한 행동을 식별하고 선택함으로써 기대 누적 보상(Expected Cumulative Reward)을 최대화하는 것이다.

이러한 용어는 레버를 당겨 작동시키는 전통적인 도박 기계인 단일 무장 밴딧(One-Armed Bandit)에서 유래하였다. 다중 무장 밴딧의 정식화(Multi-Armed Formulation)에서는 서로 다른 보상 특성(Reward Characteristic)을 제공하는 여러 독립적인 대안을 사용할 수 있다. 에이전트는 내재된 보상 분포(Reward Distribution)를 직접 관찰할 수 없으며, 실험(Experimentation)을 통해 그 특성을 발견해야 한다. 이러한 단순화된 프레임워크는 불완전한 정보(Incomplete Information)로부터 학습하는 과정의 핵심적인 문제를 반영한다.

각 이산 시간 단계(Discrete Time Step)에서 에이전트는 하나의 행동을 선택하고 해당 선택과 관련된 수치적 보상(Numerical Reward)을 제공받는다. 선택된 행동에서 생성된 보상만 관찰할 수 있으며, 선택되지 않은 행동의 잠재적 보상(Potential Reward)은 알려지지 않은 상태로 유지된다. 밴딧 피드백(Bandit Feedback)이라고 알려진 이러한 제한적 피드백 메커니즘(Limited Feedback Mechanism)은 사용 가능한 모든 대안의 결과에 접근할 수 있는 완전 정보 학습(Full-Information Learning)과 밴딧 문제를 구분하는 특징이다.

일반적인 강화학습(Reinforcement Learning) 문제와 달리 고전적인 정상 밴딧 문제(Classical Stationary Bandit Problem)는 행동 의존적 상태 전이(Action-Dependent State Transition)를 포함하지 않는다. 특정 행동을 선택하더라도 내재된 보상 분포가 변화하거나 새로운 환경 상태(Environmental State)가 결정되지 않는다. 그럼에도 불구하고 각각의 관측값(Observation)은 에이전트의 내부 지식(Internal Knowledge)과 이후의 의사결정에 영향을 미친다. 이러한 분리를 통해 연구자는 복잡한 환경 동역학(Environmental Dynamics)을 도입하지 않고 탐색(Exploration)과 활용(Exploitation)을 연구할 수 있다.

보상 분포(Reward Distribution)는 개별 행동이 수치적 결과를 생성하는 확률적 메커니즘(Probabilistic Mechanism)을 설명한다. 각 팔은 기대값(Expected Value)과 분산(Variance) 등의 통계적 특성(Statistical Property)을 가진 확률 분포로 표현된다. 기대 보상(Expected Reward)은 특정 행동을 반복적으로 선택했을 때 얻어지는 장기적인 평균 결과(Long-Term Average Outcome)를 나타내며, 분산은 개별 보상 관측값에 내재된 불확실성의 정도를 설명한다.

서로 다른 확률 분포는 다양한 유형의 보상 생성 환경(Reward-Generating Environment)을 표현할 수 있다. 베르누이 분포(Bernoulli Distribution)는 성공 또는 실패와 같은 이진 결과(Binary Outcome)를 설명하며, 가우시안 분포(Gaussian Distribution)는 지정된 평균(Mean)과 분산을 가진 연속적 보상(Continuous Reward)을 표현한다. 보상이 비대칭적 특성(Asymmetric Behavior), 제한된 범위의 결과(Bounded Outcome), 비정상적으로 큰 변동성(Unusual Variability)을 나타내는 경우에는 다른 확률 분포가 적합할 수 있다. 이러한 분포 가정(Distributional Assumption)은 학습 전략의 설계에 영향을 미친다.

실제 행동 가치(True Action Value)는 특정 행동을 선택했을 때 획득하는 기대 보상으로 정의된다. 일반적으로 이러한 가치는 알려지지 않으므로 에이전트는 이전에 관찰된 보상을 사용하여 추정 행동 가치(Estimated Action Value)를 계산한다. 표본 평균 방법(Sample-Average Method)은 특정 행동과 관련된 누적 보상을 해당 행동의 선택 횟수(Selection Count)로 나누어 이 값을 추정한다. 점진적 갱신(Incremental Update)을 사용하면 과거의 모든 관측값을 저장하지 않고도 이러한 추정값을 유지할 수 있다.

정상 밴딧 환경(Stationary Bandit Environment)에서는 각 행동과 관련된 보상 분포가 전체 상호작용 과정에서 변화하지 않는다. 따라서 적절한 통계적 가정(Statistical Assumption)하에서 충분한 표본이 수집된 행동 가치 추정값(Action-Value Estimate)은 실제 기대값(True Expected Value)으로 수렴할 수 있다. 비정상 밴딧(Nonstationary Bandit)은 시간이 지남에 따라 보상 분포가 변화할 수 있으므로 추가적인 복잡성을 발생시키며, 최근 관측값(Recent Observation)에 더 높은 중요도를 부여하는 학습 메커니즘(Learning Mechanism)을 요구한다.

보상 변동성(Reward Variability)은 최적 행동(Optimal Action)을 식별하는 난이도에 상당한 영향을 미칠 수 있다. 상대적으로 낮은 기대 보상을 가진 행동이 간혹 매우 높은 결과를 생성할 수 있으며, 반대로 최적 행동이 초기에는 기대에 미치지 못하는 관측값을 생성할 수도 있다. 따라서 신뢰할 수 있는 행동 선택(Action Selection)을 수행하려면 충분한 정보를 제공하는 표본 추출(Informative Sampling)을 통해 일시적인 통계적 변동(Statistical Fluctuation)과 실제 기대 보상의 차이를 구분해야 한다.

후회값(Regret)은 에이전트가 보상 분포에 대한 완전한 지식을 가지고 있지 않기 때문에 발생하는 성능 손실(Performance Loss)을 정량적으로 측정하는 지표이다. 최적 행동은 가장 높은 실제 기대 보상(True Expected Reward)을 가진 행동으로 정의된다. 각 의사결정 단계(Decision Step)에서 최적 기대 보상과 선택된 행동의 기대 보상 사이의 차이는 에이전트의 의사결정과 관련된 순간 의사 후회값(Instantaneous Pseudo-Regret)을 나타낸다.

누적 의사 후회값(Cumulative Pseudo-Regret)은 전체 의사결정 기간(Decision Horizon)에 걸쳐 이러한 기대 보상의 차이를 합산하여 계산한다. 에이전트의 행동 선택 과정에 대한 이 값의 기댓값은 항상 최적 행동을 선택하는 기준 전략(Reference Strategy)과 비교한 평균 성능 손실(Average Performance Loss)을 측정한다. 실제로 획득한 보상(Realized Reward)만을 기반으로 하는 비교와 달리 이러한 정식화(Formulation)는 개별 보상 관측값의 무작위 변동(Random Fluctuation)으로부터 의사결정 품질(Decision Quality)을 분리한다.

후회값 분석(Regret Analysis)은 탐색의 근본적인 비용(Exploration Cost)을 보여준다. 불확실한 행동을 선택하면 즉각적인 성능 손실이 발생할 수 있지만, 이를 통해 획득한 정보는 미래의 의사결정을 개선하고 이후의 후회값을 감소시킬 수 있다. 효과적인 밴딧 알고리즘(Bandit Algorithm)은 단순히 즉각적 보상(Immediate Reward)을 최대화하는 것이 아니라 장기 누적 후회값(Long-Term Cumulative Regret)을 최소화하고자 한다. 준선형 기대 후회값(Sublinear Expected Regret)은 시간이 지남에 따라 의사결정당 평균 성능 손실이 0에 가까워진다는 것을 의미한다.

10개 팔 테스트베드(10-Armed Testbed)는 밴딧 알고리즘을 평가하고 비교하기 위한 표준화된 실험 환경(Standardized Experimental Environment)을 제공한다. 일반적인 정식화에서는 10개의 행동을 사용할 수 있으며, 각 행동의 실제 행동 가치는 평균이 0이고 분산이 1인 표준 가우시안 분포(Standard Gaussian Distribution)에서 독립적으로 표본을 추출하여 결정한다. 이러한 값은 개별 정상 환경 실험(Stationary Experiment)이 진행되는 동안 고정되지만, 새로운 독립적인 밴딧 문제가 생성될 때마다 다시 생성된다.

에이전트가 특정 행동을 선택할 때마다 환경은 해당 행동의 실제 가치를 평균으로 하고 일반적으로 단위 분산(Unit Variance)을 가지는 가우시안 분포에서 보상을 생성한다. 에이전트는 실제 행동 가치에 접근할 수 없으며, 관찰된 보상(Observed Reward)을 통해 이를 추정해야 한다. 독립적으로 생성된 다수의 밴딧 문제에 대해 실험을 반복하면 개별 무작위 결과(Random Outcome)의 영향을 감소시키고 통계적으로 유의미한 비교(Statistically Meaningful Comparison)를 수행할 수 있다.

실험 성능(Experimental Performance)은 일반적으로 평균 보상(Average Reward), 최적 행동 선택 비율(Optimal Action Selection Percentage), 누적 후회값(Cumulative Regret)을 사용하여 평가한다. 평균 보상은 각 상호작용 단계에서 학습 전략의 효과를 나타내며, 최적 행동 선택 비율은 에이전트가 실제로 최적인 행동을 얼마나 자주 식별하고 선택하는지를 측정한다. 누적 후회값은 불완전한 의사결정(Imperfect Decision)으로 인해 발생하는 장기적인 비용을 평가하기 위한 추가적인 관점을 제공한다.

재현 가능한 10개 팔 테스트베드 구현(Reproducible Implementation)은 환경 초기화(Environment Initialization), 보상 생성(Reward Generation), 행동 선택(Action Selection), 행동 가치 추정(Action-Value Estimation), 성능 평가(Performance Evaluation)를 분리하여 구성해야 한다. 무작위 시드 관리(Random Seed Management), 일관된 상호작용 예산(Interaction Budget), 동등한 실험 조건(Experimental Condition)은 공정한 비교를 위해 필수적이다. 이러한 프레임워크는 탐욕적 방법(Greedy Method), 엡실론 탐욕적 탐색(Epsilon-Greedy Exploration), 경사 밴딧(Gradient Bandit), 상한 신뢰구간(Upper Confidence Bound, UCB) 방법, 톰슨 샘플링(Thompson Sampling)을 평가하기 위한 실질적인 기반을 확립한다.

## 01.02 Greedy and Epsilon Greedy [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

Greedy and epsilon-greedy methods are fundamental action-selection strategies in reinforcement learning that address the relationship between exploration and exploitation. Both methods rely on estimated action values to determine which available action should be selected at each decision step. Their simplicity, computational efficiency, and interpretability make them essential starting points for understanding multi-armed bandit algorithms.

The greedy method selects the action with the highest currently estimated expected reward. This strategy represents pure exploitation because it attempts to maximize immediate expected performance using the information already acquired. When multiple actions share the highest estimated value, a tie-breaking mechanism can select one of them randomly, preventing systematic preferences caused solely by action ordering or implementation details.

Action-value estimation provides the mathematical foundation for greedy decision making. Each action is associated with an estimated value calculated from previously observed rewards. In stationary bandit environments, the sample-average method provides a straightforward estimation mechanism. Whenever an action is selected, its estimated value is updated using the newly observed reward and the total number of times that action has been selected.

The incremental sample-average update adjusts the current action-value estimate by adding the difference between the observed reward and the existing estimate, divided by the action\'s updated selection count. This difference represents a reward prediction error. The incremental formulation produces the same estimate as explicitly calculating the sample average while avoiding the need to store and repeatedly process the complete reward history.

Although greedy action selection is computationally efficient, it suffers from a fundamental limitation when initial action-value estimates are inaccurate. An action that produces a favorable reward during early interactions may become the preferred choice even if its true expected reward is relatively low. Meanwhile, potentially superior actions may remain insufficiently investigated because the agent has no explicit mechanism for exploration.

Optimistic initial values provide one possible mechanism for encouraging exploration within a greedy strategy. By assigning initial action-value estimates that exceed typical expected rewards, the agent is encouraged to investigate alternatives when observed rewards reduce existing estimates. However, this mechanism primarily promotes early exploration and does not necessarily provide sufficient adaptability when reward distributions change over time.

The epsilon-greedy method extends greedy action selection by introducing a controlled probability of random exploration. At each decision step, the agent selects a greedy action with probability one minus epsilon and selects an action uniformly at random from the complete action set with probability epsilon. This formulation allows the agent to exploit its current knowledge while maintaining opportunities to discover previously underestimated alternatives.

The epsilon parameter determines the balance between exploration and exploitation. A value of zero produces a purely greedy strategy, while a value of one results in uniform random action selection. Intermediate values establish different exploration frequencies. Because random exploration includes all available actions, the probability of selecting a particular action also depends on whether that action currently possesses the highest estimated value.

A relatively small epsilon value allows the agent to concentrate on actions that appear advantageous while occasionally investigating alternative choices. A larger epsilon value increases information acquisition but may reduce immediate cumulative rewards by selecting inferior actions more frequently. The appropriate exploration rate depends on reward variability, the number of available actions, environmental stability, and the available interaction budget.

In stationary bandit problems, a constant positive epsilon ensures that every action continues to receive exploration opportunities over an indefinitely long interaction period. Under standard sampling assumptions, this enables sample-average estimates to approach their true expected values. However, persistent random exploration also causes the agent to continue selecting suboptimal actions, even after the optimal action has been reliably identified.

An epsilon decay schedule gradually reduces the exploration probability as learning progresses. Early interactions emphasize information acquisition, while later interactions increasingly exploit accumulated knowledge. Linear decay, exponential decay, and inverse-time decay represent common scheduling approaches. Nevertheless, reducing epsilon too rapidly may prevent sufficient exploration and cause premature convergence toward inferior action-selection behavior.

Theoretical convergence requires careful consideration of the relationship between exploration frequency and learning duration. A suitable decreasing exploration schedule should approach zero while maintaining sufficient opportunities to investigate every action. Under appropriate stationary assumptions, such behavior can support accurate action-value estimation and increasingly optimal decisions. Not every practical decay schedule satisfies these theoretical requirements.

Nonstationary bandit environments introduce additional challenges because previously optimal actions may become inferior as reward distributions evolve. A constant exploration probability can help the agent detect changing reward characteristics. In addition, constant step-size action-value updates assign greater importance to recent observations than traditional sample averages, improving responsiveness to environmental changes while introducing additional estimation variability.

The 10-armed testbed provides a controlled experimental framework for comparing greedy and epsilon-greedy methods. Each algorithm interacts with independently generated bandit problems under equivalent reward distributions and interaction budgets. Comparing several epsilon configurations, including zero, reveals how exploration influences learning speed, average reward, optimal action selection frequency, and cumulative regret across different experimental conditions.

A practical implementation of the C01 algorithm should organize action selection, reward generation, action-value updates, and performance measurement into a reproducible interaction loop. The WG-RL-01 repository can provide a self-contained implementation aligned with the corresponding pseudocode. Consistent random seeds, equivalent initialization settings, and repeated independent trials are important for obtaining reliable and interpretable experimental comparisons.

Greedy and epsilon-greedy methods establish the conceptual foundation for more sophisticated exploration algorithms. Although epsilon-greedy exploration is straightforward and widely applicable, it treats all randomly selected alternatives equally without explicitly considering their uncertainty or potential information value. This limitation motivates the development of Softmax exploration, gradient bandits, Upper Confidence Bound methods, and Thompson Sampling.

탐욕적 방법(Greedy Method)과 엡실론 탐욕적 방법(Epsilon-Greedy Method)은 탐색(Exploration)과 활용(Exploitation) 사이의 관계를 다루는 강화학습(Reinforcement Learning)의 기본적인 행동 선택 전략(Action-Selection Strategy)이다. 두 방법은 각 의사결정 단계(Decision Step)에서 사용 가능한 행동 중 어떤 행동을 선택할지 결정하기 위해 추정 행동 가치(Estimated Action Value)를 활용한다. 이러한 방법은 단순성(Simplicity), 계산 효율성(Computational Efficiency), 해석 가능성(Interpretability)으로 인해 다중 무장 밴딧 알고리즘(Multi-Armed Bandit Algorithm)을 이해하기 위한 필수적인 출발점이 된다.

탐욕적 방법(Greedy Method)은 현재 가장 높은 추정 기대 보상(Estimated Expected Reward)을 가진 행동을 선택한다. 이러한 전략은 이미 획득한 정보를 사용하여 즉각적인 기대 성능(Immediate Expected Performance)을 최대화하려고 하므로 순수 활용(Pure Exploitation)을 나타낸다. 여러 행동이 동일한 최고 추정 가치를 가지는 경우 동률 처리 메커니즘(Tie-Breaking Mechanism)을 통해 그중 하나를 무작위로 선택할 수 있으며, 이를 통해 행동의 배열 순서나 구현 세부사항으로 인해 발생하는 체계적인 선택 편향(Systematic Selection Bias)을 방지할 수 있다.

행동 가치 추정(Action-Value Estimation)은 탐욕적 의사결정(Greedy Decision Making)의 수학적 기반(Mathematical Foundation)을 제공한다. 각 행동은 이전에 관찰된 보상으로부터 계산된 추정 가치(Estimated Value)와 연결된다. 정상 밴딧 환경(Stationary Bandit Environment)에서는 표본 평균 방법(Sample-Average Method)이 간단하고 직관적인 추정 메커니즘(Estimation Mechanism)을 제공한다. 특정 행동이 선택될 때마다 새롭게 관찰된 보상과 해당 행동이 선택된 전체 횟수를 사용하여 추정 가치를 갱신한다.

점진적 표본 평균 갱신(Incremental Sample-Average Update)은 관찰된 보상과 기존 추정값 사이의 차이를 갱신된 행동 선택 횟수로 나눈 후 현재 행동 가치 추정값에 더하는 방식으로 수행된다. 이러한 차이는 보상 예측 오차(Reward Prediction Error)를 나타낸다. 점진적 정식화(Incremental Formulation)는 표본 평균을 직접 계산하는 것과 동일한 추정값을 생성하면서도 전체 보상 이력(Reward History)을 저장하고 반복적으로 처리할 필요성을 제거한다.

탐욕적 행동 선택(Greedy Action Selection)은 계산 효율성이 높지만 초기 행동 가치 추정값(Initial Action-Value Estimate)이 부정확할 경우 근본적인 한계(Fundamental Limitation)를 가진다. 초기 상호작용에서 유리한 보상을 생성한 행동은 실제 기대 보상이 상대적으로 낮더라도 우선적으로 선택되는 행동이 될 수 있다. 반면 잠재적으로 더 우수한 행동은 에이전트가 명시적인 탐색 메커니즘(Explicit Exploration Mechanism)을 가지고 있지 않기 때문에 충분히 조사되지 않은 상태로 남을 수 있다.

낙관적 초기값(Optimistic Initial Value)은 탐욕적 전략(Greedy Strategy) 내에서 탐색을 촉진하기 위한 하나의 메커니즘을 제공한다. 일반적인 기대 보상보다 높은 초기 행동 가치 추정값을 할당하면, 관찰된 보상에 의해 기존 추정값이 감소할 때 에이전트가 다른 대안을 조사하도록 유도할 수 있다. 그러나 이러한 메커니즘은 주로 초기 탐색(Early Exploration)을 촉진하며, 시간이 지남에 따라 보상 분포(Reward Distribution)가 변화하는 경우 충분한 적응성(Adaptability)을 반드시 제공하는 것은 아니다.

엡실론 탐욕적 방법(Epsilon-Greedy Method)은 제어된 무작위 탐색 확률(Controlled Random Exploration Probability)을 도입하여 탐욕적 행동 선택을 확장한다. 각 의사결정 단계에서 에이전트는 1에서 엡실론(Epsilon)을 뺀 확률로 탐욕적 행동(Greedy Action)을 선택하고, 엡실론에 해당하는 확률로 전체 행동 집합(Complete Action Set)에서 하나의 행동을 균등하게 무작위 선택한다. 이러한 정식화는 에이전트가 현재의 지식을 활용하는 동시에 이전에 과소평가된 대안(Underestimated Alternative)을 발견할 수 있는 기회를 유지하도록 한다.

엡실론 매개변수(Epsilon Parameter)는 탐색과 활용 사이의 균형을 결정한다. 엡실론 값이 0이면 순수 탐욕적 전략(Purely Greedy Strategy)이 되며, 값이 1이면 균등 무작위 행동 선택(Uniform Random Action Selection)이 이루어진다. 그 사이의 값은 서로 다른 탐색 빈도(Exploration Frequency)를 설정한다. 무작위 탐색에는 사용 가능한 모든 행동이 포함되므로 특정 행동이 선택될 확률은 해당 행동이 현재 가장 높은 추정 가치를 가지고 있는지에 따라서도 달라진다.

상대적으로 작은 엡실론 값은 에이전트가 유리하다고 판단되는 행동에 집중하면서도 간헐적으로 다른 행동 대안(Alternative Action)을 조사할 수 있도록 한다. 더 큰 엡실론 값은 정보 획득(Information Acquisition)을 증가시키지만 열등한 행동(Inferior Action)을 더 자주 선택하게 함으로써 즉각적인 누적 보상(Cumulative Reward)을 감소시킬 수 있다. 적절한 탐색률(Exploration Rate)은 보상 변동성(Reward Variability), 사용 가능한 행동의 수, 환경 안정성(Environmental Stability), 사용 가능한 상호작용 예산(Interaction Budget)에 따라 달라진다.

정상 밴딧 문제(Stationary Bandit Problem)에서 일정한 양의 엡실론 값(Constant Positive Epsilon)은 무한히 긴 상호작용 기간 동안 모든 행동이 지속적으로 탐색 기회(Exploration Opportunity)를 확보하도록 보장한다. 표준적인 표본 추출 가정(Standard Sampling Assumption)하에서 이러한 특성은 표본 평균 추정값이 실제 기대값(True Expected Value)에 접근하도록 한다. 그러나 지속적인 무작위 탐색(Persistent Random Exploration)은 최적 행동이 신뢰성 있게 식별된 이후에도 에이전트가 차선의 행동(Suboptimal Action)을 계속 선택하도록 만든다.

엡실론 감소 일정(Epsilon Decay Schedule)은 학습이 진행됨에 따라 탐색 확률(Exploration Probability)을 점진적으로 감소시킨다. 초기 상호작용에서는 정보 획득을 강조하는 반면, 후기 상호작용에서는 축적된 지식(Accumulated Knowledge)을 점차 더 많이 활용한다. 선형 감소(Linear Decay), 지수 감소(Exponential Decay), 역시간 감소(Inverse-Time Decay)는 일반적으로 사용되는 일정 설정 방법(Scheduling Approach)이다. 그러나 엡실론을 지나치게 빠르게 감소시키면 충분한 탐색이 이루어지지 않아 열등한 행동 선택 방식으로 조기 수렴(Premature Convergence)할 수 있다.

이론적 수렴(Theoretical Convergence)을 위해서는 탐색 빈도와 학습 기간(Learning Duration) 사이의 관계를 신중하게 고려해야 한다. 적절한 감소형 탐색 일정(Decreasing Exploration Schedule)은 모든 행동을 조사할 수 있는 충분한 기회를 유지하면서 점진적으로 0에 접근해야 한다. 적절한 정상성 가정(Stationary Assumption)하에서 이러한 행동 방식은 정확한 행동 가치 추정과 점진적으로 최적화되는 의사결정(Optimal Decision)을 지원할 수 있다. 그러나 실제로 사용되는 모든 감소 일정이 이러한 이론적 요구사항(Theoretical Requirement)을 충족하는 것은 아니다.

비정상 밴딧 환경(Nonstationary Bandit Environment)은 보상 분포가 변화함에 따라 이전에 최적이었던 행동이 열등한 행동으로 바뀔 수 있기 때문에 추가적인 문제를 발생시킨다. 일정한 탐색 확률(Constant Exploration Probability)은 에이전트가 변화하는 보상 특성(Reward Characteristic)을 감지하는 데 도움을 줄 수 있다. 또한 고정 단계 크기 행동 가치 갱신(Constant Step-Size Action-Value Update)은 전통적인 표본 평균보다 최근 관측값(Recent Observation)에 더 높은 중요도를 부여하여 추가적인 추정 변동성(Estimation Variability)을 발생시키는 대신 환경 변화에 대한 대응성(Responsiveness)을 향상시킨다.

10개 팔 테스트베드(10-Armed Testbed)는 탐욕적 방법과 엡실론 탐욕적 방법을 비교하기 위한 통제된 실험 프레임워크(Controlled Experimental Framework)를 제공한다. 각 알고리즘은 동등한 보상 분포와 상호작용 예산하에서 독립적으로 생성된 밴딧 문제와 상호작용한다. 0을 포함한 다양한 엡실론 설정(Epsilon Configuration)을 비교하면 서로 다른 실험 조건(Experimental Condition)에서 탐색이 학습 속도(Learning Speed), 평균 보상(Average Reward), 최적 행동 선택 빈도(Optimal Action Selection Frequency), 누적 후회값(Cumulative Regret)에 어떠한 영향을 미치는지 확인할 수 있다.

C01 알고리즘(C01 Algorithm)의 실제 구현(Practical Implementation)은 행동 선택(Action Selection), 보상 생성(Reward Generation), 행동 가치 갱신(Action-Value Update), 성능 측정(Performance Measurement)을 재현 가능한 상호작용 루프(Reproducible Interaction Loop)로 구성해야 한다. WG-RL-01 저장소(Repository)는 해당 의사코드(Pseudocode)와 일치하는 독립 실행형 구현(Self-Contained Implementation)을 제공할 수 있다. 일관된 무작위 시드(Random Seed), 동등한 초기화 설정(Initialization Setting), 반복적인 독립 시행(Independent Trial)은 신뢰할 수 있고 해석 가능한 실험 비교(Experimental Comparison)를 확보하는 데 중요하다.

탐욕적 방법과 엡실론 탐욕적 방법은 더욱 정교한 탐색 알고리즘(Exploration Algorithm)을 이해하기 위한 개념적 기반(Conceptual Foundation)을 확립한다. 엡실론 탐욕적 탐색(Epsilon-Greedy Exploration)은 단순하고 광범위하게 적용할 수 있지만, 무작위로 선택되는 모든 대안을 동일하게 취급하며 각 대안의 불확실성(Uncertainty)이나 잠재적 정보 가치(Potential Information Value)를 명시적으로 고려하지 않는다. 이러한 한계는 소프트맥스 탐색(Softmax Exploration), 경사 밴딧(Gradient Bandit), 상한 신뢰구간(Upper Confidence Bound, UCB) 방법, 톰슨 샘플링(Thompson Sampling)과 같은 보다 발전된 탐색 기법의 개발로 이어진다.

## 01.03 Softmax and Boltzmann Exploration [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

Softmax exploration, Boltzmann action selection, and gradient bandits provide probabilistic approaches to sequential decision making in multi-armed bandit environments. Unlike greedy methods that deterministically prioritize the highest estimated action value, these approaches construct probability distributions over available actions. This enables agents to balance exploration and exploitation through differentiated action-selection probabilities.

The fundamental limitation of epsilon-greedy exploration is that all actions receive equal probabilities during random exploration, regardless of their estimated rewards. Consequently, highly promising alternatives and consistently inferior actions may be investigated with the same exploration frequency. Softmax exploration addresses this limitation by assigning greater selection probabilities to actions associated with higher estimated values.

The Softmax function transforms a collection of numerical action values into a normalized probability distribution. Each action value is divided by a positive temperature parameter and transformed using an exponential function. The resulting exponential values are normalized by their sum across all available actions. Consequently, every action receives a positive probability, and the combined probabilities equal one.

Boltzmann action selection applies this probability distribution to stochastic decision making. Rather than always selecting the action with the highest estimated value, the agent samples an action according to its assigned probability. Actions with higher estimated rewards are generally selected more frequently, while less promising alternatives retain opportunities for exploration. This produces a graded balance between exploration and exploitation.

The temperature parameter controls the sensitivity of action-selection probabilities to differences in estimated action values. A high temperature reduces the relative influence of these differences, producing a distribution that approaches uniform random selection. A low temperature increases the concentration of probability around actions with the highest estimated values, causing the strategy to approach greedy action selection.

Temperature scheduling allows exploration behavior to change throughout the learning process. Initially, a relatively high temperature can encourage broad investigation of available actions. As additional experience is acquired, the temperature can gradually decrease to emphasize exploitation. However, excessively rapid temperature reduction may suppress exploration before action-value estimates become sufficiently reliable, resulting in persistent suboptimal behavior.

The numerical implementation of Softmax requires attention to computational stability. Directly calculating exponential values from large action-value estimates or small temperature parameters can produce numerical overflow. A stable implementation subtracts the maximum action value before exponentiation and normalization. This transformation preserves the resulting probability distribution while reducing the likelihood of numerical instability.

Softmax exploration commonly relies on action-value estimates maintained through sample-average or constant step-size updates. After selecting an action and observing its reward, the agent updates the corresponding estimated value. The revised estimates are subsequently transformed into new action-selection probabilities. This creates a continuous feedback mechanism connecting reward observations, value estimation, and probabilistic decision making.

Although Boltzmann exploration differentiates actions according to estimated rewards, it does not explicitly measure statistical uncertainty. An insufficiently sampled action with a low estimated value may receive a very small selection probability despite its potentially high true reward. Furthermore, temperature sensitivity depends on the numerical scale of rewards, requiring appropriate parameter adjustment when reward magnitudes differ across environments.

Gradient bandits introduce a fundamentally different approach by learning action preferences rather than directly estimating expected action values. Each available action is associated with a numerical preference that represents its relative desirability. These preferences are transformed into action-selection probabilities using the Softmax function. Learning occurs by adjusting preferences to increase the expected reward of the resulting stochastic policy.

The objective of a gradient bandit algorithm is to maximize the expected reward under its current action-selection probability distribution. Gradient ascent provides a mathematical mechanism for determining how changes in individual action preferences influence this objective. Because the true expected rewards are unknown, the algorithm uses observed rewards to construct stochastic gradient estimates and incrementally improve its policy.

A reward baseline is commonly introduced to reduce the variance of gradient estimates. The running average of previously observed rewards provides a practical reference against which newly received rewards can be compared. When the selected action produces a reward above the baseline, its preference increases relative to competing actions. When the reward falls below the baseline, the selected action\'s relative preference decreases.

The preference update incorporates both the difference between the observed reward and the baseline and the current action-selection probabilities. The selected action receives an adjustment proportional to one minus its selection probability, while unselected actions receive adjustments proportional to the negatives of their respective probabilities. This coordinated update modifies the complete probability distribution without observing rewards for unselected actions.

The learning rate determines the magnitude of preference adjustments during each interaction. A large learning rate enables rapid adaptation but may produce unstable probability distributions when rewards exhibit substantial variability. A small learning rate provides smoother updates but can slow the discovery of effective action-selection strategies. Appropriate learning-rate selection therefore depends on reward statistics and the required adaptation speed.

The 10-armed testbed provides a consistent experimental environment for comparing Softmax exploration and gradient bandits with greedy and epsilon-greedy methods. Average reward, optimal action selection frequency, and cumulative regret can be measured across repeated independent trials. The C05 Softmax and C03 gradient bandit implementations in WG-RL-01 should follow self-contained, pseudocode-aligned designs with reproducible experimental settings.

Softmax, Boltzmann action selection, and gradient bandits establish important foundations for probabilistic policies and policy optimization in reinforcement learning. Softmax exploration converts estimated rewards into selection probabilities, while gradient bandits directly optimize action preferences through reward feedback. These classical methods introduce principles that later extend to policy gradient algorithms and complement uncertainty-driven approaches such as Upper Confidence Bound and Thompson Sampling.

소프트맥스 탐색(Softmax Exploration), 볼츠만 행동 선택(Boltzmann Action Selection), 경사 밴딧(Gradient Bandit)은 다중 무장 밴딧 환경(Multi-Armed Bandit Environment)에서 순차적 의사결정(Sequential Decision Making)을 수행하기 위한 확률적 접근법(Probabilistic Approach)을 제공한다. 가장 높은 추정 행동 가치를 결정론적으로 우선시하는 탐욕적 방법(Greedy Method)과 달리 이러한 접근법은 사용 가능한 행동에 대한 확률 분포(Probability Distribution)를 구성한다. 이를 통해 에이전트는 차등화된 행동 선택 확률(Action-Selection Probability)을 사용하여 탐색(Exploration)과 활용(Exploitation) 사이의 균형을 유지할 수 있다.

엡실론 탐욕적 탐색(Epsilon-Greedy Exploration)의 근본적인 한계는 무작위 탐색(Random Exploration) 과정에서 추정 보상과 관계없이 모든 행동에 동일한 확률이 부여된다는 것이다. 결과적으로 높은 잠재력을 가진 대안과 지속적으로 낮은 성과를 나타내는 행동이 동일한 탐색 빈도(Exploration Frequency)로 조사될 수 있다. 소프트맥스 탐색(Softmax Exploration)은 더 높은 추정 가치(Estimated Value)와 관련된 행동에 더 높은 선택 확률(Selection Probability)을 할당함으로써 이러한 한계를 해결한다.

소프트맥스 함수(Softmax Function)는 수치적 행동 가치(Numerical Action Value)의 집합을 정규화된 확률 분포(Normalized Probability Distribution)로 변환한다. 각 행동 가치를 양의 온도 매개변수(Temperature Parameter)로 나눈 후 지수 함수(Exponential Function)를 사용하여 변환한다. 이렇게 생성된 지수값은 사용 가능한 모든 행동의 지수값 합계로 나누어 정규화된다. 결과적으로 모든 행동에는 양의 확률(Positive Probability)이 할당되며, 전체 확률의 합은 1이 된다.

볼츠만 행동 선택(Boltzmann Action Selection)은 이러한 확률 분포를 확률적 의사결정(Stochastic Decision Making)에 적용한다. 에이전트는 항상 가장 높은 추정 가치를 가진 행동을 선택하는 대신 각 행동에 할당된 확률에 따라 행동을 표본 추출(Sampling)한다. 더 높은 추정 보상을 가진 행동은 일반적으로 더 자주 선택되는 반면, 상대적으로 낮은 잠재력을 가진 대안도 탐색 기회(Exploration Opportunity)를 유지한다. 이를 통해 탐색과 활용 사이의 점진적이고 차등화된 균형을 형성할 수 있다.

온도 매개변수(Temperature Parameter)는 추정 행동 가치의 차이에 대한 행동 선택 확률의 민감도(Sensitivity)를 제어한다. 높은 온도(High Temperature)는 이러한 가치 차이의 상대적인 영향력을 감소시켜 균등 무작위 선택(Uniform Random Selection)에 가까운 확률 분포를 생성한다. 낮은 온도(Low Temperature)는 가장 높은 추정 가치를 가진 행동에 확률이 집중되는 정도를 증가시키므로 해당 전략이 탐욕적 행동 선택(Greedy Action Selection)에 가까워지도록 한다.

온도 일정 설정(Temperature Scheduling)은 학습 과정 전반에 걸쳐 탐색 행동(Exploration Behavior)을 변화시킬 수 있도록 한다. 초기에는 상대적으로 높은 온도를 사용하여 사용 가능한 행동을 광범위하게 조사하도록 유도할 수 있다. 추가적인 경험이 축적됨에 따라 온도를 점진적으로 감소시켜 활용을 강조할 수 있다. 그러나 지나치게 빠른 온도 감소(Temperature Reduction)는 행동 가치 추정값이 충분한 신뢰성을 확보하기 전에 탐색을 억제하여 지속적인 차선 행동(Suboptimal Behavior)을 발생시킬 수 있다.

소프트맥스의 수치적 구현(Numerical Implementation)에서는 계산 안정성(Computational Stability)에 주의를 기울여야 한다. 매우 큰 행동 가치 추정값이나 작은 온도 매개변수를 사용하여 지수값을 직접 계산하면 수치적 오버플로(Numerical Overflow)가 발생할 수 있다. 안정적인 구현(Stable Implementation)은 지수 변환(Exponentiation)과 정규화(Normalization)를 수행하기 전에 각 행동 가치에서 최대 행동 가치를 차감한다. 이러한 변환은 결과 확률 분포를 유지하면서 수치적 불안정성(Numerical Instability)이 발생할 가능성을 감소시킨다.

소프트맥스 탐색은 일반적으로 표본 평균 갱신(Sample-Average Update) 또는 고정 단계 크기 갱신(Constant Step-Size Update)을 통해 유지되는 행동 가치 추정값(Action-Value Estimate)을 활용한다. 에이전트는 행동을 선택하고 해당 보상을 관찰한 후 관련 추정 가치를 갱신한다. 수정된 추정값은 이후 새로운 행동 선택 확률로 변환된다. 이러한 과정은 보상 관측(Reward Observation), 가치 추정(Value Estimation), 확률적 의사결정(Probabilistic Decision Making)을 연결하는 지속적인 피드백 메커니즘(Feedback Mechanism)을 형성한다.

볼츠만 탐색(Boltzmann Exploration)은 추정 보상에 따라 행동을 차등화하지만 통계적 불확실성(Statistical Uncertainty)을 명시적으로 측정하지는 않는다. 충분한 표본이 수집되지 않은 행동은 실제로 높은 보상을 제공할 가능성이 있더라도 추정 가치가 낮으면 매우 작은 선택 확률을 할당받을 수 있다. 또한 온도 민감도(Temperature Sensitivity)는 보상의 수치적 규모(Numerical Scale)에 의존하므로 환경마다 보상의 크기가 다른 경우 적절한 매개변수 조정(Parameter Adjustment)이 필요하다.

경사 밴딧(Gradient Bandit)은 기대 행동 가치(Expected Action Value)를 직접 추정하는 대신 행동 선호도(Action Preference)를 학습하는 근본적으로 다른 접근법을 도입한다. 사용 가능한 각 행동에는 상대적인 선호 수준(Relative Desirability)을 나타내는 수치적 선호도가 할당된다. 이러한 선호도는 소프트맥스 함수를 통해 행동 선택 확률로 변환된다. 학습은 결과적으로 형성되는 확률적 정책(Stochastic Policy)의 기대 보상을 증가시키도록 행동 선호도를 조정하는 방식으로 이루어진다.

경사 밴딧 알고리즘(Gradient Bandit Algorithm)의 목적은 현재 행동 선택 확률 분포하에서 기대 보상(Expected Reward)을 최대화하는 것이다. 경사 상승법(Gradient Ascent)은 개별 행동 선호도의 변화가 이러한 목적에 어떠한 영향을 미치는지 결정하기 위한 수학적 메커니즘(Mathematical Mechanism)을 제공한다. 실제 기대 보상(True Expected Reward)은 알려지지 않으므로 알고리즘은 관찰된 보상을 사용하여 확률적 경사 추정값(Stochastic Gradient Estimate)을 구성하고 정책(Policy)을 점진적으로 개선한다.

보상 기준선(Reward Baseline)은 일반적으로 경사 추정값(Gradient Estimate)의 분산(Variance)을 감소시키기 위해 도입된다. 이전에 관찰된 보상의 누적 평균(Running Average)은 새롭게 획득한 보상을 비교하기 위한 실질적인 기준(Reference)을 제공한다. 선택된 행동이 기준선보다 높은 보상을 생성하면 경쟁 행동(Competing Action)에 비해 해당 행동의 상대적 선호도가 증가한다. 반대로 보상이 기준선보다 낮으면 선택된 행동의 상대적 선호도(Relative Preference)가 감소한다.

선호도 갱신(Preference Update)은 관찰된 보상과 기준선 사이의 차이뿐만 아니라 현재의 행동 선택 확률도 함께 반영한다. 선택된 행동에는 1에서 해당 행동의 선택 확률을 뺀 값에 비례하는 조정값(Adjustment)이 적용되며, 선택되지 않은 행동에는 각각의 선택 확률에 음의 부호를 적용한 값에 비례하는 조정값이 적용된다. 이러한 연계 갱신(Coordinated Update)은 선택되지 않은 행동의 보상을 관찰하지 않고도 전체 확률 분포(Complete Probability Distribution)를 수정한다.

학습률(Learning Rate)은 각 상호작용 과정에서 이루어지는 선호도 조정(Preference Adjustment)의 크기를 결정한다. 높은 학습률은 빠른 적응(Rapid Adaptation)을 가능하게 하지만 보상이 상당한 변동성을 나타낼 경우 불안정한 확률 분포(Unstable Probability Distribution)를 생성할 수 있다. 낮은 학습률은 보다 완만한 갱신(Smooth Update)을 제공하지만 효과적인 행동 선택 전략(Action-Selection Strategy)의 발견을 지연시킬 수 있다. 따라서 적절한 학습률 선택은 보상의 통계적 특성(Reward Statistics)과 요구되는 적응 속도(Adaptation Speed)에 따라 달라진다.

10개 팔 테스트베드(10-Armed Testbed)는 소프트맥스 탐색과 경사 밴딧을 탐욕적 방법 및 엡실론 탐욕적 방법과 비교하기 위한 일관된 실험 환경(Experimental Environment)을 제공한다. 반복적인 독립 시행(Independent Trial)을 통해 평균 보상(Average Reward), 최적 행동 선택 빈도(Optimal Action Selection Frequency), 누적 후회값(Cumulative Regret)을 측정할 수 있다. WG-RL-01 저장소의 C05 소프트맥스(Softmax)와 C03 경사 밴딧(Gradient Bandit) 구현은 재현 가능한 실험 설정(Reproducible Experimental Setting)을 갖춘 독립 실행형 설계(Self-Contained Design)와 의사코드 정렬 설계(Pseudocode-Aligned Design)를 따라야 한다.

소프트맥스, 볼츠만 행동 선택, 경사 밴딧은 강화학습에서 확률적 정책(Probabilistic Policy)과 정책 최적화(Policy Optimization)를 이해하기 위한 중요한 기반을 확립한다. 소프트맥스 탐색은 추정 보상을 선택 확률로 변환하는 반면, 경사 밴딧은 보상 피드백(Reward Feedback)을 통해 행동 선호도를 직접 최적화한다. 이러한 고전적 방법(Classical Method)은 이후 정책 경사 알고리즘(Policy Gradient Algorithm)으로 확장되는 기본 원리를 도입하며, 상한 신뢰구간(Upper Confidence Bound, UCB)과 톰슨 샘플링(Thompson Sampling)과 같은 불확실성 기반 접근법(Uncertainty-Driven Approach)을 보완한다.

## 01.04 Upper Confidence Bound UCB [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Upper Confidence Bound (UCB) is a fundamental exploration strategy in reinforcement learning that addresses sequential decision making under uncertainty. Unlike greedy and epsilon-greedy methods, which primarily rely on estimated action values and random exploration, UCB incorporates statistical uncertainty directly into action selection. This enables an agent to prioritize actions that offer either high estimated rewards or significant opportunities for information acquisition.

The central principle of UCB is optimism in the face of uncertainty. When an action has been selected only a limited number of times, its estimated reward may differ substantially from its true expected value. Instead of immediately rejecting such an action, the algorithm assigns an additional exploration bonus that reflects its uncertainty. This optimistic evaluation encourages the investigation of insufficiently sampled alternatives.

The UCB action-selection criterion combines two components: an estimated action value representing exploitation and an uncertainty-dependent confidence bonus representing exploration. At each decision step, the agent selects the action with the highest combined score. Unlike epsilon-greedy exploration, which randomly investigates alternatives, UCB systematically directs exploration toward actions whose potential rewards remain insufficiently understood.

A common UCB formulation calculates the score of each action by adding its estimated reward to an exploration coefficient multiplied by the square root of the natural logarithm of the total interaction count divided by the action\'s selection count. This mathematical structure ensures that frequently selected actions receive smaller exploration bonuses, while actions with limited observations receive relatively larger bonuses.

The logarithmic dependence on the total interaction count allows the exploration bonus of neglected actions to increase gradually as the experiment progresses. Consequently, an action that has not been selected for an extended period may eventually become sufficiently attractive to investigate again. Meanwhile, the denominator increases whenever an action is selected, reducing its uncertainty bonus as additional reward observations become available.

The exploration coefficient controls the relative importance of statistical uncertainty in the action-selection process. A coefficient of zero reduces UCB to a greedy strategy, while larger coefficients increase the preference for insufficiently sampled actions. An excessively large coefficient may cause unnecessary exploration, whereas an excessively small coefficient may prevent the discovery of superior alternatives. Appropriate parameter selection is therefore essential.

The theoretical foundation of UCB is closely related to concentration inequalities, which characterize the probability that a sample mean deviates from its true expected value. Under suitable assumptions, such as independent bounded rewards, these inequalities provide confidence intervals around estimated action values. The upper endpoint of such an interval represents an optimistic estimate that accounts for both observed performance and statistical uncertainty.

UCB1 is a classical algorithm that applies this principle to stationary multi-armed bandit problems with bounded rewards. For rewards within the interval from zero to one, its standard exploration bonus is the square root of twice the natural logarithm of the interaction count divided by the action\'s selection count. This formulation provides a mathematically justified balance between exploration and exploitation under its stated assumptions.

One of the most important theoretical properties of UCB1 is its logarithmic expected cumulative regret under standard stationary stochastic bandit assumptions. For each suboptimal action, the expected number of selections grows logarithmically with the decision horizon, with constants depending on the reward gap. Consequently, the average regret per interaction approaches zero as the number of decisions increases.

Initialization requires special consideration because the confidence bonus contains the action-selection count in its denominator. When an action has never been selected, this denominator is zero. A practical implementation can initially select every available action once or assign unvisited actions an effectively infinite UCB score. Both approaches ensure that every alternative receives an initial observation before conventional confidence calculations begin.

Action-value estimation within UCB commonly uses incremental sample-average updates. After selecting an action and receiving its reward, the agent increments the corresponding selection count and adjusts the estimated value using the observed prediction error. The updated estimate and selection count are subsequently used to calculate a new confidence bonus. This process requires only a small amount of memory for each available action.

Although standard UCB performs effectively in stationary environments, its confidence estimates can become misleading when reward distributions change over time. Historical observations may dominate action-value estimates, while large accumulated selection counts can suppress exploration of previously investigated alternatives. Discounted UCB and sliding-window UCB address these limitations by reducing the influence of outdated observations and selection statistics.

The effectiveness of UCB also depends on the relationship between reward distributions and the assumptions underlying its confidence bounds. Standard UCB1 guarantees do not directly apply to unbounded Gaussian rewards without additional analysis or modification. Variance-aware and distribution-specific UCB variants can provide more appropriate uncertainty estimates when reward variability differs substantially across actions or when alternative statistical assumptions are required.

The 10-armed testbed provides a controlled framework for experimentally comparing UCB with greedy, epsilon-greedy, and Softmax exploration. Performance can be evaluated using average reward, optimal action selection frequency, and cumulative regret across repeated independent trials. Testing multiple exploration coefficients reveals the relationship between uncertainty-driven exploration, early learning behavior, and long-term decision quality.

The C02 implementation in the WG-RL-01 repository should organize action-value initialization, selection-count management, confidence bonus calculation, reward generation, and incremental updates into a self-contained interaction loop. Implementation order should follow the corresponding pseudocode, with explicit handling of unvisited actions and consistent time-step indexing. Reproducible random seeds and equivalent experimental conditions support reliable comparisons.

Upper Confidence Bound methods establish an important foundation for statistically informed exploration in reinforcement learning. Their ability to integrate estimated rewards with uncertainty distinguishes them from purely random or preference-based exploration strategies. The principle of optimism under uncertainty subsequently extends to contextual bandits, model-based reinforcement learning, and other sequential decision frameworks, while complementing Bayesian approaches such as Thompson Sampling.

상한 신뢰구간(Upper Confidence Bound, UCB)은 불확실성(Uncertainty)하에서 순차적 의사결정(Sequential Decision Making)을 수행하기 위한 강화학습(Reinforcement Learning)의 기본적인 탐색 전략(Exploration Strategy)이다. 주로 추정 행동 가치와 무작위 탐색에 의존하는 탐욕적 방법(Greedy Method) 및 엡실론 탐욕적 방법(Epsilon-Greedy Method)과 달리 UCB는 통계적 불확실성(Statistical Uncertainty)을 행동 선택에 직접 반영한다. 이를 통해 에이전트는 높은 추정 보상을 제공하거나 상당한 정보 획득(Information Acquisition) 기회를 제공하는 행동을 우선적으로 선택할 수 있다.

UCB의 핵심 원리는 불확실성하에서의 낙관주의(Optimism in the Face of Uncertainty)이다. 특정 행동이 제한된 횟수만큼 선택된 경우 해당 행동의 추정 보상(Estimated Reward)은 실제 기대값(True Expected Value)과 상당한 차이를 나타낼 수 있다. 알고리즘은 이러한 행동을 즉시 배제하는 대신 불확실성을 반영하는 추가적인 탐색 보너스(Exploration Bonus)를 할당한다. 이러한 낙관적 평가(Optimistic Evaluation)는 충분한 표본이 수집되지 않은 대안을 조사하도록 유도한다.

UCB 행동 선택 기준(Action-Selection Criterion)은 활용(Exploitation)을 나타내는 추정 행동 가치(Estimated Action Value)와 탐색(Exploration)을 나타내는 불확실성 의존적 신뢰 보너스(Uncertainty-Dependent Confidence Bonus)의 두 가지 구성요소를 결합한다. 각 의사결정 단계에서 에이전트는 가장 높은 결합 점수(Combined Score)를 가진 행동을 선택한다. 대안을 무작위로 조사하는 엡실론 탐욕적 탐색(Epsilon-Greedy Exploration)과 달리 UCB는 잠재적 보상이 충분히 파악되지 않은 행동을 체계적으로 탐색한다.

일반적인 UCB 정식화(UCB Formulation)는 전체 상호작용 횟수(Total Interaction Count)의 자연로그(Natural Logarithm)를 해당 행동의 선택 횟수(Action Selection Count)로 나눈 값의 제곱근(Square Root)에 탐색 계수(Exploration Coefficient)를 곱한 후, 이를 추정 보상에 더하여 각 행동의 점수를 계산한다. 이러한 수학적 구조(Mathematical Structure)는 자주 선택된 행동에는 더 작은 탐색 보너스를 부여하고, 제한된 관측값을 가진 행동에는 상대적으로 더 큰 탐색 보너스를 부여하도록 한다.

전체 상호작용 횟수에 대한 로그 의존성(Logarithmic Dependence)은 실험이 진행됨에 따라 선택되지 않은 행동의 탐색 보너스가 점진적으로 증가하도록 한다. 결과적으로 장기간 선택되지 않은 행동은 시간이 지남에 따라 다시 조사할 가치가 충분한 행동으로 평가될 수 있다. 한편 특정 행동이 선택될 때마다 분모(Denominator)가 증가하므로 추가적인 보상 관측값(Reward Observation)이 확보됨에 따라 해당 행동의 불확실성 보너스(Uncertainty Bonus)는 감소한다.

탐색 계수(Exploration Coefficient)는 행동 선택 과정에서 통계적 불확실성의 상대적 중요도를 제어한다. 탐색 계수가 0이면 UCB는 탐욕적 전략(Greedy Strategy)으로 축소되며, 더 큰 계수는 충분한 표본이 수집되지 않은 행동에 대한 선호도를 증가시킨다. 지나치게 큰 계수는 불필요한 탐색(Unnecessary Exploration)을 발생시킬 수 있는 반면, 지나치게 작은 계수는 더 우수한 대안의 발견을 방해할 수 있다. 따라서 적절한 매개변수 선택(Parameter Selection)이 필수적이다.

UCB의 이론적 기반(Theoretical Foundation)은 표본 평균(Sample Mean)이 실제 기대값에서 벗어날 확률을 설명하는 집중 부등식(Concentration Inequality)과 밀접하게 관련되어 있다. 독립적이고 유계인 보상(Independent Bounded Reward)과 같은 적절한 가정하에서 이러한 부등식은 추정 행동 가치에 대한 신뢰구간(Confidence Interval)을 제공한다. 이러한 구간의 상한값(Upper Endpoint)은 관찰된 성능과 통계적 불확실성을 모두 고려하는 낙관적 추정값(Optimistic Estimate)을 나타낸다.

UCB1은 이러한 원리를 유계 보상(Bounded Reward)을 가진 정상 다중 무장 밴딧 문제(Stationary Multi-Armed Bandit Problem)에 적용하는 고전적 알고리즘(Classical Algorithm)이다. 보상이 0에서 1 사이의 범위에 존재하는 경우 표준 탐색 보너스(Standard Exploration Bonus)는 전체 상호작용 횟수의 자연로그에 2를 곱하고 이를 해당 행동의 선택 횟수로 나눈 값의 제곱근으로 계산된다. 이러한 정식화는 명시된 가정하에서 탐색과 활용 사이의 수학적으로 정당화된 균형(Mathematically Justified Balance)을 제공한다.

UCB1의 가장 중요한 이론적 특성(Theoretical Property) 중 하나는 표준적인 정상 확률적 밴딧 가정(Stationary Stochastic Bandit Assumption)하에서 기대 누적 후회값(Expected Cumulative Regret)이 로그 수준으로 증가한다는 것이다. 각각의 차선 행동(Suboptimal Action)에 대한 기대 선택 횟수(Expected Selection Count)는 의사결정 기간(Decision Horizon)에 대해 로그 수준으로 증가하며, 관련 상수는 보상 격차(Reward Gap)에 의존한다. 결과적으로 의사결정 횟수가 증가함에 따라 상호작용당 평균 후회값(Average Regret per Interaction)은 0에 접근한다.

신뢰 보너스의 분모에 행동 선택 횟수가 포함되므로 초기화(Initialization) 과정에서는 특별한 고려가 필요하다. 특정 행동이 한 번도 선택되지 않은 경우 해당 분모는 0이 된다. 실제 구현(Practical Implementation)에서는 사용 가능한 모든 행동을 초기에 한 번씩 선택하거나, 아직 선택되지 않은 행동(Unvisited Action)에 사실상 무한대의 UCB 점수(Infinite UCB Score)를 할당할 수 있다. 두 접근법 모두 일반적인 신뢰 보너스 계산이 시작되기 전에 모든 대안이 초기 관측값(Initial Observation)을 확보하도록 보장한다.

UCB의 행동 가치 추정(Action-Value Estimation)은 일반적으로 점진적 표본 평균 갱신(Incremental Sample-Average Update)을 사용한다. 에이전트는 행동을 선택하고 해당 보상을 획득한 후 관련 행동의 선택 횟수를 증가시키고 관찰된 예측 오차(Prediction Error)를 사용하여 추정 가치를 조정한다. 갱신된 추정값과 선택 횟수는 이후 새로운 신뢰 보너스(Confidence Bonus)를 계산하는 데 사용된다. 이러한 과정은 사용 가능한 각 행동에 대해 적은 양의 메모리(Memory)만을 요구한다.

표준 UCB(Standard UCB)는 정상 환경(Stationary Environment)에서 효과적인 성능을 제공하지만, 시간이 지남에 따라 보상 분포(Reward Distribution)가 변화하는 경우 신뢰도 추정값(Confidence Estimate)이 실제 상황을 부정확하게 반영할 수 있다. 과거 관측값(Historical Observation)이 행동 가치 추정에 지배적인 영향을 미칠 수 있으며, 크게 누적된 선택 횟수는 이전에 조사된 대안에 대한 탐색을 억제할 수 있다. 할인 UCB(Discounted UCB)와 슬라이딩 윈도우 UCB(Sliding-Window UCB)는 오래된 관측값과 선택 통계(Selection Statistics)의 영향력을 감소시킴으로써 이러한 한계를 해결한다.

UCB의 효과는 보상 분포와 신뢰 상한(Confidence Bound)의 기반이 되는 가정 사이의 관계에도 의존한다. 표준 UCB1의 이론적 보장(Theoretical Guarantee)은 추가적인 분석이나 수정 없이 비유계 가우시안 보상(Unbounded Gaussian Reward)에 직접 적용되지 않는다. 분산 인식 UCB(Variance-Aware UCB)와 분포 특화 UCB 변형(Distribution-Specific UCB Variant)은 행동마다 보상 변동성(Reward Variability)이 상당히 다르거나 다른 통계적 가정(Statistical Assumption)이 요구되는 경우 더욱 적절한 불확실성 추정값(Uncertainty Estimate)을 제공할 수 있다.

10개 팔 테스트베드(10-Armed Testbed)는 UCB를 탐욕적 방법(Greedy Method), 엡실론 탐욕적 방법(Epsilon-Greedy Method), 소프트맥스 탐색(Softmax Exploration)과 실험적으로 비교하기 위한 통제된 프레임워크(Controlled Framework)를 제공한다. 반복적인 독립 시행(Independent Trial)을 통해 평균 보상(Average Reward), 최적 행동 선택 빈도(Optimal Action Selection Frequency), 누적 후회값(Cumulative Regret)을 사용하여 성능을 평가할 수 있다. 다양한 탐색 계수를 시험하면 불확실성 기반 탐색(Uncertainty-Driven Exploration), 초기 학습 행동(Early Learning Behavior), 장기 의사결정 품질(Long-Term Decision Quality) 사이의 관계를 확인할 수 있다.

WG-RL-01 저장소(Repository)의 C02 구현(Implementation)은 행동 가치 초기화(Action-Value Initialization), 선택 횟수 관리(Selection-Count Management), 신뢰 보너스 계산(Confidence Bonus Calculation), 보상 생성(Reward Generation), 점진적 갱신(Incremental Update)을 독립 실행형 상호작용 루프(Self-Contained Interaction Loop)로 구성해야 한다. 구현 순서(Implementation Order)는 해당 의사코드(Pseudocode)를 따라야 하며, 아직 선택되지 않은 행동에 대한 명시적 처리(Explicit Handling)와 일관된 시간 단계 인덱싱(Time-Step Indexing)을 포함해야 한다. 재현 가능한 무작위 시드(Reproducible Random Seed)와 동등한 실험 조건(Equivalent Experimental Condition)은 신뢰할 수 있는 비교를 지원한다.

상한 신뢰구간 방법(Upper Confidence Bound Method)은 강화학습에서 통계적 정보에 기반한 탐색(Statistically Informed Exploration)을 이해하기 위한 중요한 기반을 확립한다. 추정 보상과 불확실성을 통합하는 능력은 UCB를 순수 무작위 탐색(Purely Random Exploration) 또는 선호도 기반 탐색(Preference-Based Exploration) 전략과 구분하는 특징이다. 불확실성하에서의 낙관주의(Optimism under Uncertainty) 원리는 이후 문맥적 밴딧(Contextual Bandit), 모델 기반 강화학습(Model-Based Reinforcement Learning), 기타 순차적 의사결정 프레임워크(Sequential Decision Framework)로 확장되며, 톰슨 샘플링(Thompson Sampling)과 같은 베이지안 접근법(Bayesian Approach)을 보완한다.

## 01.05 Thompson Sampling [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Thompson Sampling is a Bayesian exploration strategy that addresses the balance between exploration and exploitation in sequential decision making. Unlike greedy methods that rely on point estimates or Upper Confidence Bound methods that introduce explicit exploration bonuses, Thompson Sampling represents uncertainty through probability distributions. Action selection is performed by sampling from these distributions and choosing the most promising alternative.

The fundamental principle of Thompson Sampling is probability matching. Each action is selected according to the posterior probability that it represents the optimal choice under the assumed statistical model. Actions with high estimated rewards are naturally favored, while actions with substantial uncertainty retain opportunities for exploration. This mechanism integrates information acquisition and reward maximization within a unified probabilistic framework.

Bayesian inference provides the mathematical foundation for Thompson Sampling. Before collecting observations, the agent assigns a prior probability distribution to the unknown reward parameters of each action. As new rewards become available, the prior distribution is updated using the likelihood of the observed data. The resulting posterior distribution represents the agent\'s current knowledge and uncertainty about the underlying reward parameters.

The Beta-Bernoulli model provides a classical implementation of Thompson Sampling for binary reward environments. Each action produces either a success or a failure according to an unknown Bernoulli probability. A Beta distribution represents uncertainty about this probability using two positive shape parameters. Because the Beta distribution is conjugate to the Bernoulli likelihood, posterior updates can be performed efficiently without numerical integration.

At each decision step, the agent independently samples a candidate success probability from the posterior distribution associated with each action. The action producing the highest sampled probability is selected, and its actual reward is observed. The corresponding posterior distribution is then updated. This interaction cycle allows the agent to continuously refine its knowledge while making decisions based on its current probabilistic beliefs.

In the Beta-Bernoulli implementation, observing a successful outcome increases the first shape parameter by one, while observing a failed outcome increases the second parameter by one. These parameters therefore accumulate evidence about the selected action. As observations increase, the posterior distribution generally becomes more concentrated, reflecting reduced uncertainty about the action\'s underlying success probability.

Prior distribution selection influences the initial exploration behavior of Thompson Sampling. A Beta distribution with both shape parameters equal to one represents a uniform prior over possible success probabilities. Informative priors can incorporate existing domain knowledge, while weakly informative priors allow observed rewards to dominate progressively. Incorrectly concentrated priors may delay the discovery of superior actions.

Thompson Sampling naturally adjusts exploration intensity as evidence accumulates. During early interactions, broad posterior distributions generate diverse samples, encouraging the investigation of multiple alternatives. As posterior uncertainty decreases, actions with superior expected rewards are selected more consistently. Unlike epsilon-greedy exploration, this adaptive behavior does not require an explicit random exploration probability or decay schedule.

Continuous reward environments require probability models appropriate to their underlying reward distributions. For Gaussian rewards with known observation variance, a Gaussian prior over the unknown mean produces a Gaussian posterior. Thompson Sampling can then draw candidate mean rewards from these posterior distributions. When both the mean and variance are unknown, more comprehensive Bayesian models can represent uncertainty in both parameters.

The distinction between Thompson Sampling and Upper Confidence Bound methods lies primarily in their treatment of uncertainty. UCB constructs an optimistic score by adding a confidence bonus to an estimated reward, whereas Thompson Sampling draws a plausible reward parameter from a posterior distribution. UCB generally produces deterministic decisions given identical statistics and tie-breaking rules, while Thompson Sampling remains inherently stochastic.

Under suitable stationary stochastic bandit assumptions, Thompson Sampling can achieve logarithmic expected cumulative regret. Its theoretical performance depends on the reward model, prior distribution, and statistical differences between competing actions. For classical Bernoulli bandits, appropriately constructed Thompson Sampling algorithms can achieve asymptotically optimal regret, demonstrating the effectiveness of Bayesian uncertainty-driven exploration.

Nonstationary environments introduce challenges because conventional Bayesian posterior updates accumulate historical evidence under the assumption of stable reward parameters. As posterior distributions become increasingly concentrated, the agent may respond slowly to changing reward characteristics. Discounted posterior updates, sliding-window observations, and dynamic Bayesian models can improve adaptability by reducing the influence of outdated information.

Computational complexity depends on the probability distributions and inference mechanisms employed by the algorithm. Conjugate Bayesian models enable efficient posterior updates and direct random sampling with minimal memory requirements. More complex reward models may require approximate inference techniques such as variational inference or Markov Chain Monte Carlo sampling, increasing computational costs and implementation complexity.

The 10-armed testbed provides a controlled experimental framework for comparing Thompson Sampling with epsilon-greedy, Softmax, gradient bandits, and UCB methods. Binary reward experiments can employ Beta-Bernoulli models, while Gaussian reward experiments require compatible continuous probability models. Average reward, optimal action selection frequency, and cumulative regret provide consistent evaluation criteria across repeated independent trials.

The C06 implementation in the WG-RL-01 repository should organize prior initialization, posterior sampling, action selection, reward observation, and posterior updating into a self-contained interaction loop. Implementation order should follow the corresponding pseudocode. Reproducible random seeds, compatible reward models, equivalent interaction budgets, and consistent evaluation conditions are essential for reliable experimental comparisons.

Thompson Sampling establishes an important foundation for Bayesian decision making in reinforcement learning. Its ability to represent uncertainty explicitly and translate probabilistic beliefs into actions extends beyond classical multi-armed bandits. Related principles support contextual bandits, Bayesian optimization, posterior sampling for reinforcement learning, and adaptive decision systems operating under incomplete information and uncertain environmental conditions.

톰슨 샘플링(Thompson Sampling)은 순차적 의사결정(Sequential Decision Making)에서 탐색(Exploration)과 활용(Exploitation) 사이의 균형을 다루는 베이지안 탐색 전략(Bayesian Exploration Strategy)이다. 점 추정값(Point Estimate)에 의존하는 탐욕적 방법(Greedy Method)이나 명시적인 탐색 보너스(Explicit Exploration Bonus)를 도입하는 상한 신뢰구간(Upper Confidence Bound, UCB) 방법과 달리, 톰슨 샘플링은 확률 분포(Probability Distribution)를 통해 불확실성(Uncertainty)을 표현한다. 이러한 분포에서 표본을 추출하고 가장 유망한 대안을 선택하는 방식으로 행동 선택(Action Selection)이 수행된다.

톰슨 샘플링의 기본 원리는 확률 일치(Probability Matching)이다. 각 행동은 가정된 통계적 모델(Statistical Model)하에서 해당 행동이 최적의 선택(Optimal Choice)일 사후 확률(Posterior Probability)에 따라 선택된다. 높은 추정 보상(Estimated Reward)을 가진 행동은 자연스럽게 우선시되는 반면, 상당한 불확실성을 가진 행동도 지속적으로 탐색 기회(Exploration Opportunity)를 확보한다. 이러한 메커니즘은 정보 획득(Information Acquisition)과 보상 최대화(Reward Maximization)를 통합된 확률적 프레임워크(Probabilistic Framework) 내에서 결합한다.

베이지안 추론(Bayesian Inference)은 톰슨 샘플링의 수학적 기반(Mathematical Foundation)을 제공한다. 관측값을 수집하기 전에 에이전트는 각 행동의 알려지지 않은 보상 매개변수(Unknown Reward Parameter)에 사전 확률 분포(Prior Probability Distribution)를 할당한다. 새로운 보상이 확보되면 관찰된 데이터의 가능도(Likelihood)를 사용하여 사전 분포(Prior Distribution)를 갱신한다. 결과적으로 생성되는 사후 분포(Posterior Distribution)는 기저 보상 매개변수(Underlying Reward Parameter)에 대한 에이전트의 현재 지식과 불확실성을 나타낸다.

베타-베르누이 모델(Beta-Bernoulli Model)은 이진 보상 환경(Binary Reward Environment)에서 톰슨 샘플링을 구현하기 위한 고전적인 방법을 제공한다. 각 행동은 알려지지 않은 베르누이 확률(Bernoulli Probability)에 따라 성공 또는 실패를 생성한다. 베타 분포(Beta Distribution)는 두 개의 양의 형상 매개변수(Positive Shape Parameter)를 사용하여 이러한 확률에 대한 불확실성을 표현한다. 베타 분포는 베르누이 가능도(Bernoulli Likelihood)에 대한 켤레 사전 분포(Conjugate Prior Distribution)이므로 수치 적분(Numerical Integration) 없이 효율적으로 사후 분포를 갱신할 수 있다.

각 의사결정 단계(Decision Step)에서 에이전트는 각 행동과 관련된 사후 분포로부터 후보 성공 확률(Candidate Success Probability)을 독립적으로 표본 추출(Sampling)한다. 가장 높은 표본 확률(Sampled Probability)을 생성한 행동이 선택되며, 해당 행동의 실제 보상(Actual Reward)이 관찰된다. 이후 관련 사후 분포가 갱신된다. 이러한 상호작용 주기(Interaction Cycle)는 에이전트가 현재의 확률적 신념(Probabilistic Belief)을 기반으로 의사결정을 수행하면서 지속적으로 자신의 지식을 개선할 수 있도록 한다.

베타-베르누이 구현(Beta-Bernoulli Implementation)에서는 성공적인 결과(Successful Outcome)가 관찰되면 첫 번째 형상 매개변수가 1만큼 증가하고, 실패한 결과(Failed Outcome)가 관찰되면 두 번째 형상 매개변수가 1만큼 증가한다. 따라서 이러한 매개변수는 선택된 행동에 대한 증거(Evidence)를 누적한다. 관측값이 증가함에 따라 사후 분포는 일반적으로 더욱 집중된 형태(Concentrated Distribution)를 나타내며, 이는 해당 행동의 기저 성공 확률(Underlying Success Probability)에 대한 불확실성이 감소함을 반영한다.

사전 분포 선택(Prior Distribution Selection)은 톰슨 샘플링의 초기 탐색 행동(Initial Exploration Behavior)에 영향을 미친다. 두 형상 매개변수가 모두 1인 베타 분포는 가능한 성공 확률에 대한 균등 사전 분포(Uniform Prior Distribution)를 나타낸다. 정보적 사전 분포(Informative Prior)는 기존의 도메인 지식(Domain Knowledge)을 반영할 수 있으며, 약한 정보적 사전 분포(Weakly Informative Prior)는 관찰된 보상이 점진적으로 지배적인 영향을 미치도록 한다. 부정확하게 집중된 사전 분포는 더 우수한 대안의 발견을 지연시킬 수 있다.

톰슨 샘플링은 증거가 축적됨에 따라 탐색 강도(Exploration Intensity)를 자연스럽게 조정한다. 초기 상호작용에서는 넓은 사후 분포(Broad Posterior Distribution)가 다양한 표본을 생성하여 여러 대안을 조사하도록 유도한다. 사후 불확실성(Posterior Uncertainty)이 감소함에 따라 더 높은 기대 보상(Expected Reward)을 가진 행동이 더욱 일관되게 선택된다. 엡실론 탐욕적 탐색(Epsilon-Greedy Exploration)과 달리 이러한 적응적 행동(Adaptive Behavior)은 명시적인 무작위 탐색 확률(Random Exploration Probability)이나 감소 일정(Decay Schedule)을 요구하지 않는다.

연속 보상 환경(Continuous Reward Environment)에서는 기저 보상 분포(Underlying Reward Distribution)에 적합한 확률 모델(Probability Model)이 필요하다. 관측 분산(Observation Variance)이 알려진 가우시안 보상(Gaussian Reward)의 경우, 알려지지 않은 평균에 대한 가우시안 사전 분포(Gaussian Prior Distribution)는 가우시안 사후 분포(Gaussian Posterior Distribution)를 생성한다. 톰슨 샘플링은 이러한 사후 분포로부터 후보 평균 보상(Candidate Mean Reward)을 표본 추출할 수 있다. 평균(Mean)과 분산(Variance)이 모두 알려지지 않은 경우에는 더욱 포괄적인 베이지안 모델(Bayesian Model)을 통해 두 매개변수의 불확실성을 표현할 수 있다.

톰슨 샘플링과 상한 신뢰구간 방법의 차이는 주로 불확실성을 처리하는 방식에 있다. UCB는 추정 보상에 신뢰 보너스(Confidence Bonus)를 추가하여 낙관적 점수(Optimistic Score)를 구성하는 반면, 톰슨 샘플링은 사후 분포로부터 가능한 보상 매개변수(Plausible Reward Parameter)를 표본 추출한다. UCB는 동일한 통계 정보(Statistical Information)와 동률 처리 규칙(Tie-Breaking Rule)이 주어지면 일반적으로 결정론적 의사결정(Deterministic Decision Making)을 수행하지만, 톰슨 샘플링은 본질적으로 확률적(Stochastic) 특성을 유지한다.

적절한 정상 확률적 밴딧 가정(Stationary Stochastic Bandit Assumption)하에서 톰슨 샘플링은 로그 수준의 기대 누적 후회값(Logarithmic Expected Cumulative Regret)을 달성할 수 있다. 이론적 성능(Theoretical Performance)은 보상 모델(Reward Model), 사전 분포, 경쟁 행동 사이의 통계적 차이(Statistical Difference)에 의존한다. 고전적인 베르누이 밴딧(Bernoulli Bandit)의 경우 적절하게 구성된 톰슨 샘플링 알고리즘은 점근적으로 최적인 후회값(Asymptotically Optimal Regret)을 달성할 수 있으며, 이는 베이지안 불확실성 기반 탐색(Bayesian Uncertainty-Driven Exploration)의 효과를 보여준다.

비정상 환경(Nonstationary Environment)은 기존의 베이지안 사후 분포 갱신(Bayesian Posterior Update)이 안정적인 보상 매개변수(Stable Reward Parameter)를 가정하여 과거 증거(Historical Evidence)를 누적하기 때문에 추가적인 문제를 발생시킨다. 사후 분포가 점차 집중됨에 따라 에이전트는 변화하는 보상 특성(Reward Characteristic)에 느리게 대응할 수 있다. 할인 사후 분포 갱신(Discounted Posterior Update), 슬라이딩 윈도우 관측(Sliding-Window Observation), 동적 베이지안 모델(Dynamic Bayesian Model)은 오래된 정보의 영향력을 감소시킴으로써 적응성(Adaptability)을 향상시킬 수 있다.

계산 복잡도(Computational Complexity)는 알고리즘에서 사용되는 확률 분포와 추론 메커니즘(Inference Mechanism)에 따라 달라진다. 켤레 베이지안 모델(Conjugate Bayesian Model)은 최소한의 메모리 요구사항(Memory Requirement)으로 효율적인 사후 분포 갱신과 직접적인 무작위 표본 추출(Direct Random Sampling)을 가능하게 한다. 더욱 복잡한 보상 모델은 변분 추론(Variational Inference)이나 마르코프 연쇄 몬테카를로 표본 추출(Markov Chain Monte Carlo Sampling, MCMC)과 같은 근사 추론 기법(Approximate Inference Technique)을 요구할 수 있으며, 이에 따라 계산 비용(Computational Cost)과 구현 복잡도(Implementation Complexity)가 증가한다.

10개 팔 테스트베드(10-Armed Testbed)는 톰슨 샘플링을 엡실론 탐욕적 방법(Epsilon-Greedy Method), 소프트맥스(Softmax), 경사 밴딧(Gradient Bandit), UCB 방법과 비교하기 위한 통제된 실험 프레임워크(Controlled Experimental Framework)를 제공한다. 이진 보상 실험(Binary Reward Experiment)은 베타-베르누이 모델을 사용할 수 있는 반면, 가우시안 보상 실험(Gaussian Reward Experiment)은 호환되는 연속 확률 모델(Continuous Probability Model)을 요구한다. 평균 보상(Average Reward), 최적 행동 선택 빈도(Optimal Action Selection Frequency), 누적 후회값(Cumulative Regret)은 반복적인 독립 시행(Independent Trial)에서 일관된 평가 기준(Evaluation Criterion)을 제공한다.

WG-RL-01 저장소(Repository)의 C06 구현(Implementation)은 사전 분포 초기화(Prior Initialization), 사후 분포 표본 추출(Posterior Sampling), 행동 선택(Action Selection), 보상 관측(Reward Observation), 사후 분포 갱신(Posterior Updating)을 독립 실행형 상호작용 루프(Self-Contained Interaction Loop)로 구성해야 한다. 구현 순서(Implementation Order)는 해당 의사코드(Pseudocode)를 따라야 한다. 재현 가능한 무작위 시드(Reproducible Random Seed), 호환되는 보상 모델(Compatible Reward Model), 동등한 상호작용 예산(Equivalent Interaction Budget), 일관된 평가 조건(Consistent Evaluation Condition)은 신뢰할 수 있는 실험 비교(Experimental Comparison)를 위해 필수적이다.

톰슨 샘플링은 강화학습에서 베이지안 의사결정(Bayesian Decision Making)을 이해하기 위한 중요한 기반을 확립한다. 불확실성을 명시적으로 표현하고 확률적 신념을 행동으로 변환하는 능력은 고전적인 다중 무장 밴딧(Classical Multi-Armed Bandit)의 범위를 넘어 확장된다. 관련 원리는 문맥적 밴딧(Contextual Bandit), 베이지안 최적화(Bayesian Optimization), 강화학습을 위한 사후 분포 표본 추출(Posterior Sampling for Reinforcement Learning, PSRL), 그리고 불완전한 정보(Incomplete Information)와 불확실한 환경 조건(Uncertain Environmental Condition)하에서 작동하는 적응형 의사결정 시스템(Adaptive Decision System)을 지원한다.

## 01.06 Brute Force Search and Its Limits [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Brute force search is a fundamental computational approach that attempts to identify an optimal solution by systematically examining all possible candidates within a defined search space. In reinforcement learning, it can be applied to action selection, action sequences, and policy evaluation. Although exhaustive enumeration provides a conceptually straightforward optimization mechanism, its computational requirements increase rapidly as decision problems become more complex.

In multi-armed bandit problems, brute force evaluation can be interpreted as systematically investigating every available action to determine its expected reward. If the true reward distributions are unknown, each action must be sampled repeatedly to obtain reliable estimates. Unlike adaptive exploration strategies, uniform exhaustive evaluation does not dynamically allocate sampling resources according to observed rewards or statistical uncertainty.

The distinction between exhaustive enumeration and statistical evaluation is particularly important in stochastic environments. Evaluating every available action once does not guarantee identification of the optimal action because individual rewards may differ substantially from their expected values. Reliable comparisons require repeated observations, and the necessary sampling budget depends on reward variability, differences between expected rewards, and the desired confidence level.

Brute force search becomes significantly more expensive when sequential decisions involve multiple interacting actions. If an agent has a fixed number of available actions at each decision step, the number of possible action sequences grows exponentially with the planning horizon. This phenomenon, known as combinatorial explosion, makes exhaustive evaluation increasingly impractical even when individual decisions appear relatively simple.

Policy enumeration introduces another dimension of computational complexity. In a finite environment, a deterministic stationary policy specifies one action for every decision state. The number of possible policies therefore grows exponentially with the number of states when multiple actions are available. Evaluating every candidate policy requires substantial computational resources, particularly when each evaluation involves repeated interactions with a stochastic environment.

FrozenLake provides a controlled environment for demonstrating brute force search and its limitations. An agent navigates a discrete grid containing a starting position, frozen surfaces, holes, and a goal. Available actions correspond to movement in four directions. Under deterministic transition settings, exhaustive search can investigate candidate action sequences and identify successful paths, subject to the specified search horizon and evaluation criteria.

A brute force implementation for FrozenLake can generate all candidate action sequences up to a predetermined maximum length. Each sequence is evaluated by resetting the environment and executing its actions until the goal is reached, a terminal failure occurs, or the sequence is exhausted. Successful candidates can be compared using cumulative reward, discounted return, or path length, depending on the optimization objective.

The computational burden of exhaustive action-sequence enumeration becomes evident even in relatively small FrozenLake configurations. With four available actions, a sequence of ten decisions produces 1,048,576 possible combinations of exactly that length. Increasing the sequence length to twenty produces more than one trillion combinations. These figures demonstrate why exhaustive enumeration becomes unsuitable for environments requiring extended planning horizons.

Search efficiency can be improved by terminating unsuccessful sequences early and eliminating redundant exploration. In deterministic environments, repeated visits to equivalent states may reveal unnecessary cycles that can be excluded under appropriate assumptions. However, introducing pruning, state deduplication, or heuristic guidance changes the search procedure from unrestricted brute force toward more structured planning and optimization methods.

Stochastic transitions introduce additional limitations because identical action sequences may produce different outcomes across independent executions. A sequence that succeeds in one trial may fail in another due to environmental randomness. Reliable evaluation therefore requires repeated simulations to estimate expected return and success probability. This additional sampling requirement multiplies the computational cost associated with exhaustive candidate enumeration.

Another important limitation is that a fixed action sequence represents open-loop decision making rather than a state-dependent policy. In stochastic environments, the agent may arrive at an unexpected state after executing an action. A predetermined sequence cannot adapt to such deviations, whereas a closed-loop policy selects subsequent actions according to the observed state. Exhaustive policy enumeration can address this distinction but introduces substantially greater complexity.

Brute force search nevertheless provides an important reference for evaluating more efficient reinforcement learning algorithms. In sufficiently small deterministic environments, exhaustive evaluation can establish an optimal solution within a defined candidate space. This reference allows researchers to measure solution quality, computational efficiency, and optimality gaps. It also supports implementation verification by providing independently calculated benchmark results.

The C04 implementation in the WG-RL-01 repository should organize candidate generation, environment initialization, sequence execution, terminal condition handling, and performance evaluation into a self-contained experimental procedure. Implementation order should follow the corresponding pseudocode. Deterministic FrozenLake configurations provide reproducible baseline conditions, while explicit search limits prevent excessive computational resource consumption.

Experimental comparisons should measure candidate counts, environment interaction counts, execution time, success rates, and achieved returns. Evaluating different grid sizes and planning horizons reveals how computational requirements increase with problem complexity. Such experiments also distinguish computational efficiency from sample efficiency, since reducing enumeration overhead does not necessarily reduce the number of environment interactions required for reliable evaluation.

The limitations of brute force search motivate more efficient approaches to sequential decision making. Dynamic programming exploits reusable state-value calculations, Monte Carlo methods estimate returns from sampled episodes, and temporal difference learning updates estimates through observed transitions. These methods avoid explicit enumeration of every possible action sequence or policy by exploiting environmental structure or accumulated experience.

Brute force search establishes a conceptual baseline for understanding why reinforcement learning requires efficient exploration, value estimation, and policy optimization. Although exhaustive enumeration remains useful for small-scale verification and controlled experiments, its exponential computational growth limits practical scalability. These limitations motivate the transition from independent bandit decisions to Markov Decision Processes, where actions influence future states and long-term rewards.

무차별 대입 탐색(Brute Force Search)은 정의된 탐색 공간(Search Space) 내에서 가능한 모든 후보를 체계적으로 조사하여 최적해(Optimal Solution)를 식별하는 기본적인 계산 접근법(Computational Approach)이다. 강화학습(Reinforcement Learning)에서는 행동 선택(Action Selection), 행동 시퀀스(Action Sequence), 정책 평가(Policy Evaluation)에 적용할 수 있다. 완전 열거(Exhaustive Enumeration)는 개념적으로 직관적인 최적화 메커니즘(Optimization Mechanism)을 제공하지만, 의사결정 문제가 복잡해질수록 계산 요구사항(Computational Requirement)이 급격하게 증가한다.

다중 무장 밴딧 문제(Multi-Armed Bandit Problem)에서 무차별 대입 평가는 각 행동의 기대 보상(Expected Reward)을 결정하기 위해 사용 가능한 모든 행동을 체계적으로 조사하는 것으로 해석할 수 있다. 실제 보상 분포(True Reward Distribution)가 알려지지 않은 경우 신뢰할 수 있는 추정값(Reliable Estimate)을 확보하기 위해 각 행동을 반복적으로 표본 추출해야 한다. 적응형 탐색 전략(Adaptive Exploration Strategy)과 달리 균등 완전 평가(Uniform Exhaustive Evaluation)는 관찰된 보상이나 통계적 불확실성(Statistical Uncertainty)에 따라 표본 추출 자원(Sampling Resource)을 동적으로 할당하지 않는다.

완전 열거(Exhaustive Enumeration)와 통계적 평가(Statistical Evaluation) 사이의 차이는 확률적 환경(Stochastic Environment)에서 특히 중요하다. 개별 보상(Individual Reward)은 기대값과 상당한 차이를 나타낼 수 있으므로 사용 가능한 모든 행동을 한 번씩 평가하는 것만으로는 최적 행동(Optimal Action)의 식별을 보장할 수 없다. 신뢰할 수 있는 비교를 위해서는 반복적인 관측(Repeated Observation)이 필요하며, 요구되는 표본 추출 예산(Sampling Budget)은 보상 변동성(Reward Variability), 기대 보상 사이의 차이, 목표 신뢰 수준(Desired Confidence Level)에 따라 달라진다.

순차적 의사결정(Sequential Decision Making)이 상호작용하는 여러 행동을 포함하는 경우 무차별 대입 탐색의 계산 비용(Computational Cost)은 크게 증가한다. 에이전트가 각 의사결정 단계(Decision Step)에서 고정된 수의 행동을 사용할 수 있다면 가능한 행동 시퀀스의 수는 계획 지평(Planning Horizon)에 따라 지수적으로 증가한다. 조합 폭발(Combinatorial Explosion)이라고 알려진 이러한 현상은 개별 의사결정이 상대적으로 단순해 보이는 경우에도 완전 평가(Exhaustive Evaluation)를 점차 비현실적인 방법으로 만든다.

정책 열거(Policy Enumeration)는 계산 복잡도(Computational Complexity)의 또 다른 측면을 도입한다. 유한 환경(Finite Environment)에서 결정론적 정상 정책(Deterministic Stationary Policy)은 각각의 의사결정 상태(Decision State)에 대해 하나의 행동을 지정한다. 따라서 여러 행동을 사용할 수 있는 경우 가능한 정책의 수는 상태의 수에 따라 지수적으로 증가한다. 모든 후보 정책(Candidate Policy)을 평가하려면 상당한 계산 자원(Computational Resource)이 필요하며, 특히 각각의 평가가 확률적 환경과의 반복적인 상호작용을 포함하는 경우 더욱 많은 자원이 요구된다.

프로즌레이크(FrozenLake)는 무차별 대입 탐색과 그 한계를 설명하기 위한 통제된 환경(Controlled Environment)을 제공한다. 에이전트는 시작 위치(Starting Position), 얼어붙은 표면(Frozen Surface), 구멍(Hole), 목표 지점(Goal)을 포함하는 이산 격자(Discrete Grid) 내에서 이동한다. 사용 가능한 행동은 네 방향으로의 이동에 해당한다. 결정론적 상태 전이 설정(Deterministic Transition Setting)하에서 완전 탐색은 지정된 탐색 지평(Search Horizon)과 평가 기준(Evaluation Criterion)에 따라 후보 행동 시퀀스를 조사하고 성공적인 경로(Successful Path)를 식별할 수 있다.

프로즌레이크의 무차별 대입 구현(Brute Force Implementation)은 사전에 정의된 최대 길이(Predetermined Maximum Length)까지 가능한 모든 후보 행동 시퀀스를 생성할 수 있다. 각 시퀀스는 환경을 초기화한 후 목표 지점에 도달하거나 종료 실패(Terminal Failure)가 발생하거나 시퀀스의 모든 행동이 소진될 때까지 실행하는 방식으로 평가된다. 성공적인 후보는 최적화 목적(Optimization Objective)에 따라 누적 보상(Cumulative Reward), 할인 수익(Discounted Return), 경로 길이(Path Length)를 사용하여 비교할 수 있다.

행동 시퀀스 완전 열거(Exhaustive Action-Sequence Enumeration)의 계산 부담(Computational Burden)은 상대적으로 작은 프로즌레이크 구성에서도 명확하게 나타난다. 사용 가능한 행동이 네 개인 경우 10번의 의사결정으로 구성된 시퀀스는 정확히 해당 길이에서 1,048,576개의 가능한 조합(Possible Combination)을 생성한다. 시퀀스 길이(Sequence Length)를 20으로 증가시키면 1조 개 이상의 조합이 생성된다. 이러한 수치는 확장된 계획 지평(Extended Planning Horizon)을 요구하는 환경에서 완전 열거가 부적합해지는 이유를 보여준다.

탐색 효율성(Search Efficiency)은 실패한 시퀀스를 조기에 종료하고 중복 탐색(Redundant Exploration)을 제거함으로써 향상시킬 수 있다. 결정론적 환경(Deterministic Environment)에서 동일한 상태를 반복적으로 방문하는 것은 적절한 가정하에서 제거할 수 있는 불필요한 순환(Unnecessary Cycle)을 나타낼 수 있다. 그러나 가지치기(Pruning), 상태 중복 제거(State Deduplication), 휴리스틱 기반 탐색 유도(Heuristic Guidance)를 도입하면 탐색 절차는 제한 없는 무차별 대입 방식에서 더욱 구조화된 계획 및 최적화 방법(Structured Planning and Optimization Method)으로 발전하게 된다.

확률적 상태 전이(Stochastic Transition)는 동일한 행동 시퀀스가 독립적인 실행(Independent Execution)마다 서로 다른 결과를 생성할 수 있기 때문에 추가적인 한계를 발생시킨다. 한 번의 시행에서 성공한 시퀀스가 환경의 무작위성(Environmental Randomness)으로 인해 다른 시행에서는 실패할 수 있다. 따라서 신뢰할 수 있는 평가를 위해서는 기대 수익(Expected Return)과 성공 확률(Success Probability)을 추정하기 위한 반복적인 시뮬레이션(Repeated Simulation)이 필요하다. 이러한 추가적인 표본 추출 요구사항은 후보 완전 열거와 관련된 계산 비용을 배가시킨다.

또 다른 중요한 한계는 고정된 행동 시퀀스(Fixed Action Sequence)가 상태 의존적 정책(State-Dependent Policy)이 아니라 개루프 의사결정(Open-Loop Decision Making)을 나타낸다는 것이다. 확률적 환경에서는 에이전트가 특정 행동을 실행한 후 예상하지 못한 상태(Unexpected State)에 도달할 수 있다. 사전에 결정된 시퀀스(Predetermined Sequence)는 이러한 편차에 적응할 수 없지만, 폐루프 정책(Closed-Loop Policy)은 관찰된 상태(Observed State)에 따라 후속 행동(Subsequent Action)을 선택한다. 완전 정책 열거(Exhaustive Policy Enumeration)는 이러한 차이를 해결할 수 있지만 훨씬 더 높은 계산 복잡도를 발생시킨다.

그럼에도 불구하고 무차별 대입 탐색은 더욱 효율적인 강화학습 알고리즘(Reinforcement Learning Algorithm)을 평가하기 위한 중요한 기준(Reference)을 제공한다. 충분히 작은 결정론적 환경에서는 완전 평가를 통해 정의된 후보 공간(Candidate Space) 내에서 최적해를 확립할 수 있다. 이러한 기준은 연구자가 해의 품질(Solution Quality), 계산 효율성(Computational Efficiency), 최적성 격차(Optimality Gap)를 측정할 수 있도록 한다. 또한 독립적으로 계산된 벤치마크 결과(Benchmark Result)를 제공함으로써 구현 검증(Implementation Verification)을 지원한다.

WG-RL-01 저장소(Repository)의 C04 구현(Implementation)은 후보 생성(Candidate Generation), 환경 초기화(Environment Initialization), 시퀀스 실행(Sequence Execution), 종료 조건 처리(Terminal Condition Handling), 성능 평가(Performance Evaluation)를 독립 실행형 실험 절차(Self-Contained Experimental Procedure)로 구성해야 한다. 구현 순서(Implementation Order)는 해당 의사코드(Pseudocode)를 따라야 한다. 결정론적 프로즌레이크 구성(Deterministic FrozenLake Configuration)은 재현 가능한 기준 조건(Reproducible Baseline Condition)을 제공하며, 명시적인 탐색 제한(Explicit Search Limit)은 과도한 계산 자원 소비(Computational Resource Consumption)를 방지한다.

실험적 비교(Experimental Comparison)에서는 후보 수(Candidate Count), 환경 상호작용 횟수(Environment Interaction Count), 실행 시간(Execution Time), 성공률(Success Rate), 달성 수익(Achieved Return)을 측정해야 한다. 서로 다른 격자 크기(Grid Size)와 계획 지평을 평가하면 문제 복잡도(Problem Complexity)에 따라 계산 요구사항이 어떻게 증가하는지 확인할 수 있다. 이러한 실험은 계산 효율성(Computational Efficiency)과 표본 효율성(Sample Efficiency)을 구분하는 데에도 도움이 된다. 열거 과정의 부가 비용(Enumeration Overhead)을 감소시키는 것이 신뢰할 수 있는 평가에 필요한 환경 상호작용 횟수의 감소를 반드시 의미하지는 않기 때문이다.

무차별 대입 탐색의 한계는 순차적 의사결정을 위한 더욱 효율적인 접근법의 개발을 촉진한다. 동적 계획법(Dynamic Programming)은 재사용 가능한 상태 가치 계산(State-Value Calculation)을 활용하고, 몬테카를로 방법(Monte Carlo Method)은 표본 추출된 에피소드(Sampled Episode)로부터 수익을 추정하며, 시간차 학습(Temporal Difference Learning)은 관찰된 상태 전이(Observed Transition)를 통해 추정값을 갱신한다. 이러한 방법은 환경 구조(Environmental Structure) 또는 축적된 경험(Accumulated Experience)을 활용함으로써 가능한 모든 행동 시퀀스나 정책을 명시적으로 열거하는 과정을 회피한다.

무차별 대입 탐색은 강화학습에서 효율적인 탐색(Efficient Exploration), 가치 추정(Value Estimation), 정책 최적화(Policy Optimization)가 필요한 이유를 이해하기 위한 개념적 기준(Conceptual Baseline)을 확립한다. 완전 열거는 소규모 검증(Small-Scale Verification)과 통제된 실험(Controlled Experiment)에서 여전히 유용하지만, 지수적인 계산량 증가(Exponential Computational Growth)는 실질적인 확장성(Practical Scalability)을 제한한다. 이러한 한계는 독립적인 밴딧 의사결정(Independent Bandit Decision)에서 행동이 미래 상태(Future State)와 장기 보상(Long-Term Reward)에 영향을 미치는 마르코프 의사결정 과정(Markov Decision Process, MDP)으로의 전환을 촉진한다.

## 01.07 From Bandits to Full MDPs

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

The transition from multi-armed bandits to full Markov Decision Processes (MDPs) represents a fundamental expansion of reinforcement learning from independent action selection to state-dependent sequential decision making. While bandit problems focus on identifying actions that maximize expected immediate rewards, MDPs incorporate environmental states, transition dynamics, and delayed rewards that influence the consequences of future decisions.

In a classical multi-armed bandit problem, selecting an action produces a reward without explicitly changing the decision state of the environment. The agent repeatedly chooses among available alternatives and improves its estimates through observed outcomes. Although previous observations influence subsequent decisions through learning, the selected action does not directly determine a new environmental state within the standard bandit formulation.

A Markov Decision Process introduces a structured representation of environmental interactions through states, actions, transition probabilities, rewards, and a discount factor. At each decision step, the agent observes its current state, selects an action, receives a reward, and transitions to another state. Consequently, the quality of an action depends not only on its immediate reward but also on the future opportunities created by the resulting state.

The Markov property establishes that the probability distribution of the next state and reward depends on the current state and selected action rather than the complete interaction history. This property enables sequential decision problems to be represented using state-dependent mathematical models. When the state representation satisfies this condition, agents can evaluate future consequences without explicitly maintaining every previous observation.

The concept of a policy becomes central when moving from bandits to MDPs. A policy defines how an agent selects actions in different environmental states. A deterministic policy assigns a specific action to each state, while a stochastic policy defines a probability distribution over available actions. Unlike a single bandit action, a policy represents a coordinated decision-making strategy capable of governing an entire sequence of interactions.

Policy selection provides an intermediate framework connecting classical bandit algorithms with full reinforcement learning problems. Instead of treating individual environmental actions as bandit arms, each candidate policy can be treated as a separate arm. Selecting an arm corresponds to executing its associated policy for an entire episode and observing the resulting return. This formulation transforms policy evaluation into a higher-level bandit problem.

FrozenLake provides a controlled experimental environment for demonstrating policy selection as a bandit problem. The environment contains discrete states representing grid locations, movement actions, terminal holes, and a goal state. Candidate policies specify how the agent should navigate from different locations. Each policy can be evaluated by executing an episode and measuring its accumulated reward, success, or discounted return.

A candidate policy set can contain predefined navigation strategies, randomly generated state-action mappings, or policies constructed using available environmental knowledge. Each candidate must remain fixed during its evaluation to preserve a consistent relationship between the corresponding bandit arm and its reward distribution. The bandit algorithm then learns which complete policy produces the highest expected episodic return.

The epsilon-greedy algorithm can be adapted to select among candidate FrozenLake policies. During exploitation, the agent chooses the policy with the highest estimated episodic return. During exploration, it randomly selects a policy from the available candidate set. After executing the selected policy, the observed return is used to update its estimated value through an incremental sample-average or another suitable estimation mechanism.

Upper Confidence Bound methods provide an alternative approach to policy selection by incorporating uncertainty into policy evaluation. Each candidate policy receives a score combining its estimated episodic return with an exploration bonus derived from its selection count. Policies that have been evaluated infrequently receive additional exploration opportunities, enabling the agent to allocate its episode budget more systematically.

Deterministic FrozenLake configurations provide a reproducible baseline for investigating this framework. When the initial state, transition dynamics, and candidate policies are fixed and deterministic, repeated execution produces identical outcomes for each policy. Stochastic configurations introduce variability in episodic returns, making repeated policy evaluation necessary and providing a more meaningful demonstration of uncertainty-driven exploration.

Despite its conceptual usefulness, policy selection as a bandit does not fully exploit the internal structure of an MDP. The algorithm observes the return associated with an entire policy but does not directly learn which individual state-action decisions contributed to success or failure. This limitation is closely related to the credit assignment problem, which concerns the distribution of responsibility for delayed rewards across earlier decisions.

Policy-space scalability introduces another significant limitation. For a finite environment with multiple available actions, the number of deterministic stationary policies grows exponentially with the number of decision states. Treating every possible policy as an independent bandit arm therefore becomes computationally impractical. Restricting the candidate set improves feasibility but cannot guarantee discovery of the globally optimal policy.

The FrozenLake variants of C01 and C02 in WG-RL-01 can demonstrate epsilon-greedy and UCB policy selection through self-contained experimental procedures. Candidate policies, episode execution, return calculation, selection-count management, and policy-value updates should follow the corresponding pseudocode. Evaluation should compare average return, success rate, policy selection frequency, and cumulative regret relative to the best candidate policy.

Full reinforcement learning addresses these limitations by learning reusable information about individual states and state-action pairs. Value functions estimate expected future returns, while Bellman equations express relationships between current values and subsequent rewards. These mathematical structures allow experience collected under one policy to support broader decision improvement without explicitly evaluating every possible policy independently.

Policy selection as a bandit establishes a conceptual bridge between immediate reward optimization and long-term sequential decision making. It demonstrates how complete behavioral strategies can become exploration alternatives while revealing the limitations of treating policies as independent candidates. These insights motivate the formal study of Markov Decision Processes, Bellman equations, value functions, and efficient policy optimization methods.

다중 무장 밴딧(Multi-Armed Bandit)에서 완전한 마르코프 의사결정 과정(Markov Decision Process, MDP)으로의 전환은 강화학습(Reinforcement Learning)이 독립적인 행동 선택(Independent Action Selection)에서 상태 의존적 순차적 의사결정(State-Dependent Sequential Decision Making)으로 근본적으로 확장되는 것을 의미한다. 밴딧 문제(Bandit Problem)는 기대 즉각적 보상(Expected Immediate Reward)을 최대화하는 행동을 식별하는 데 집중하는 반면, MDP는 미래 의사결정의 결과에 영향을 미치는 환경 상태(Environmental State), 상태 전이 동역학(Transition Dynamics), 지연 보상(Delayed Reward)을 포함한다.

고전적인 다중 무장 밴딧 문제(Classical Multi-Armed Bandit Problem)에서 행동을 선택하면 환경의 의사결정 상태(Decision State)를 명시적으로 변경하지 않고 보상이 생성된다. 에이전트는 사용 가능한 대안 중에서 반복적으로 행동을 선택하고 관찰된 결과(Observed Outcome)를 통해 추정값을 개선한다. 이전 관측값(Previous Observation)은 학습을 통해 후속 의사결정에 영향을 미치지만, 표준 밴딧 정식화(Standard Bandit Formulation)에서는 선택된 행동이 새로운 환경 상태를 직접 결정하지 않는다.

마르코프 의사결정 과정(Markov Decision Process)은 상태(State), 행동(Action), 상태 전이 확률(Transition Probability), 보상(Reward), 할인 계수(Discount Factor)를 통해 환경 상호작용(Environmental Interaction)을 구조적으로 표현한다. 각 의사결정 단계(Decision Step)에서 에이전트는 현재 상태를 관찰하고 행동을 선택하며, 보상을 획득한 후 다른 상태로 전이한다. 결과적으로 행동의 품질(Action Quality)은 즉각적인 보상뿐만 아니라 해당 행동으로 인해 도달한 상태가 제공하는 미래 기회(Future Opportunity)에도 의존한다.

마르코프 속성(Markov Property)은 다음 상태(Next State)와 보상의 확률 분포(Probability Distribution)가 전체 상호작용 이력(Complete Interaction History)이 아니라 현재 상태(Current State)와 선택된 행동(Selected Action)에 의존한다는 것을 확립한다. 이러한 속성을 통해 순차적 의사결정 문제(Sequential Decision Problem)를 상태 의존적 수학 모델(State-Dependent Mathematical Model)로 표현할 수 있다. 상태 표현(State Representation)이 이러한 조건을 충족하면 에이전트는 모든 이전 관측값을 명시적으로 유지하지 않고도 미래 결과(Future Consequence)를 평가할 수 있다.

밴딧에서 MDP로 전환할 때 정책(Policy)의 개념은 핵심적인 역할을 한다. 정책은 에이전트가 서로 다른 환경 상태에서 행동을 선택하는 방법을 정의한다. 결정론적 정책(Deterministic Policy)은 각 상태에 특정 행동을 할당하는 반면, 확률적 정책(Stochastic Policy)은 사용 가능한 행동에 대한 확률 분포를 정의한다. 단일 밴딧 행동(Single Bandit Action)과 달리 정책은 전체 상호작용 시퀀스(Interaction Sequence)를 제어할 수 있는 조정된 의사결정 전략(Coordinated Decision-Making Strategy)을 나타낸다.

정책 선택(Policy Selection)은 고전적인 밴딧 알고리즘(Classical Bandit Algorithm)과 완전한 강화학습 문제(Full Reinforcement Learning Problem)를 연결하는 중간 프레임워크(Intermediate Framework)를 제공한다. 개별 환경 행동(Individual Environmental Action)을 밴딧의 팔(Bandit Arm)로 취급하는 대신 각각의 후보 정책(Candidate Policy)을 별도의 팔로 취급할 수 있다. 하나의 팔을 선택하는 것은 관련 정책을 전체 에피소드(Episode) 동안 실행하고 결과 수익(Return)을 관찰하는 것에 해당한다. 이러한 정식화는 정책 평가(Policy Evaluation)를 상위 수준의 밴딧 문제(Higher-Level Bandit Problem)로 변환한다.

프로즌레이크(FrozenLake)는 정책 선택을 밴딧 문제로 설명하기 위한 통제된 실험 환경(Controlled Experimental Environment)을 제공한다. 해당 환경은 격자 위치(Grid Location)를 나타내는 이산 상태(Discrete State), 이동 행동(Movement Action), 종료 상태에 해당하는 구멍(Terminal Hole), 목표 상태(Goal State)를 포함한다. 후보 정책은 에이전트가 서로 다른 위치에서 어떻게 이동해야 하는지를 지정한다. 각 정책은 하나의 에피소드를 실행하고 누적 보상(Accumulated Reward), 성공 여부(Success), 할인 수익(Discounted Return)을 측정함으로써 평가할 수 있다.

후보 정책 집합(Candidate Policy Set)은 사전에 정의된 이동 전략(Predefined Navigation Strategy), 무작위로 생성된 상태-행동 매핑(State-Action Mapping), 또는 사용 가능한 환경 지식(Environmental Knowledge)을 활용하여 구성된 정책을 포함할 수 있다. 각 후보 정책은 관련 밴딧 팔과 보상 분포(Reward Distribution) 사이의 일관된 관계를 유지하기 위해 평가 과정에서 고정되어야 한다. 이후 밴딧 알고리즘은 어떤 전체 정책(Complete Policy)이 가장 높은 기대 에피소드 수익(Expected Episodic Return)을 생성하는지를 학습한다.

엡실론 탐욕적 알고리즘(Epsilon-Greedy Algorithm)은 프로즌레이크의 후보 정책 중 하나를 선택하도록 확장할 수 있다. 활용(Exploitation) 과정에서 에이전트는 가장 높은 추정 에피소드 수익(Estimated Episodic Return)을 가진 정책을 선택한다. 탐색(Exploration) 과정에서는 사용 가능한 후보 정책 집합에서 하나의 정책을 무작위로 선택한다. 선택된 정책을 실행한 후 관찰된 수익(Observed Return)은 점진적 표본 평균(Incremental Sample Average) 또는 다른 적절한 추정 메커니즘(Estimation Mechanism)을 통해 해당 정책의 추정 가치를 갱신하는 데 사용된다.

상한 신뢰구간(Upper Confidence Bound, UCB) 방법은 정책 평가에 불확실성(Uncertainty)을 반영함으로써 정책 선택을 위한 대안적 접근법(Alternative Approach)을 제공한다. 각 후보 정책에는 추정 에피소드 수익과 해당 정책의 선택 횟수(Selection Count)로부터 계산된 탐색 보너스(Exploration Bonus)를 결합한 점수가 할당된다. 평가 빈도가 낮은 정책에는 추가적인 탐색 기회(Exploration Opportunity)가 제공되며, 이를 통해 에이전트는 에피소드 예산(Episode Budget)을 더욱 체계적으로 할당할 수 있다.

결정론적 프로즌레이크 구성(Deterministic FrozenLake Configuration)은 이러한 프레임워크를 조사하기 위한 재현 가능한 기준 환경(Reproducible Baseline)을 제공한다. 초기 상태(Initial State), 상태 전이 동역학(Transition Dynamics), 후보 정책이 고정되어 있고 결정론적인 경우 각 정책을 반복적으로 실행하면 동일한 결과(Identical Outcome)가 생성된다. 확률적 구성(Stochastic Configuration)은 에피소드 수익에 변동성(Variability)을 도입하므로 반복적인 정책 평가(Repeated Policy Evaluation)가 필요하며, 불확실성 기반 탐색(Uncertainty-Driven Exploration)을 더욱 의미 있게 설명할 수 있다.

개념적 유용성(Conceptual Usefulness)에도 불구하고 밴딧으로서의 정책 선택(Policy Selection as a Bandit)은 MDP의 내부 구조(Internal Structure)를 완전히 활용하지 못한다. 알고리즘은 전체 정책과 관련된 수익을 관찰하지만, 어떤 개별 상태-행동 의사결정(State-Action Decision)이 성공이나 실패에 기여했는지를 직접적으로 학습하지 않는다. 이러한 한계는 지연 보상에 대한 책임을 이전 의사결정에 어떻게 분배할 것인지 다루는 기여도 할당 문제(Credit Assignment Problem)와 밀접하게 관련되어 있다.

정책 공간 확장성(Policy-Space Scalability)은 또 다른 중요한 한계를 발생시킨다. 여러 행동을 사용할 수 있는 유한 환경(Finite Environment)에서는 결정론적 정상 정책(Deterministic Stationary Policy)의 수가 의사결정 상태의 수에 따라 지수적으로 증가한다. 따라서 가능한 모든 정책을 독립적인 밴딧 팔(Independent Bandit Arm)로 취급하는 것은 계산적으로 비현실적(Computationally Impractical)이 된다. 후보 정책 집합을 제한하면 실행 가능성(Feasibility)은 향상되지만 전역 최적 정책(Globally Optimal Policy)의 발견을 보장할 수는 없다.

WG-RL-01의 C01 및 C02 프로즌레이크 변형(FrozenLake Variant)은 독립 실행형 실험 절차(Self-Contained Experimental Procedure)를 통해 엡실론 탐욕적 정책 선택(Epsilon-Greedy Policy Selection)과 UCB 정책 선택(UCB Policy Selection)을 시연할 수 있다. 후보 정책(Candidate Policy), 에피소드 실행(Episode Execution), 수익 계산(Return Calculation), 선택 횟수 관리(Selection-Count Management), 정책 가치 갱신(Policy-Value Update)은 해당 의사코드(Pseudocode)를 따라야 한다. 평가 과정에서는 평균 수익(Average Return), 성공률(Success Rate), 정책 선택 빈도(Policy Selection Frequency), 최상의 후보 정책(Best Candidate Policy)을 기준으로 한 누적 후회값(Cumulative Regret)을 비교해야 한다.

완전한 강화학습(Full Reinforcement Learning)은 개별 상태와 상태-행동 쌍(State-Action Pair)에 대한 재사용 가능한 정보(Reusable Information)를 학습함으로써 이러한 한계를 해결한다. 가치 함수(Value Function)는 기대 미래 수익(Expected Future Return)을 추정하는 반면, 벨만 방정식(Bellman Equation)은 현재 가치(Current Value)와 후속 보상(Subsequent Reward) 사이의 관계를 표현한다. 이러한 수학적 구조(Mathematical Structure)는 하나의 정책하에서 수집된 경험이 가능한 모든 정책을 독립적으로 명시적 평가하지 않고도 더욱 광범위한 의사결정 개선(Decision Improvement)을 지원하도록 한다.

밴딧으로서의 정책 선택(Policy Selection as a Bandit)은 즉각적 보상 최적화(Immediate Reward Optimization)와 장기 순차적 의사결정(Long-Term Sequential Decision Making)을 연결하는 개념적 가교(Conceptual Bridge)를 확립한다. 이는 완전한 행동 전략(Complete Behavioral Strategy)이 어떻게 탐색 대안(Exploration Alternative)이 될 수 있는지를 보여주는 동시에 정책을 독립적인 후보로 취급하는 방식의 한계를 드러낸다. 이러한 통찰은 마르코프 의사결정 과정(Markov Decision Process), 벨만 방정식(Bellman Equation), 가치 함수(Value Function), 효율적인 정책 최적화 방법(Efficient Policy Optimization Method)에 대한 체계적인 학습으로 이어진다.
