**Volume 10. Reinforcement Learning**


# 02. MDP and Bellman Equation

## 02.00 Markov Property

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

The Markov Property is a fundamental mathematical principle underlying Reinforcement Learning (RL), stochastic processes, and sequential decision-making systems. It states that the probability distribution of future states depends only on the current state and the current action, rather than the complete history of previous states and actions, provided that the current state contains all relevant information required to predict future outcomes.

This principle is commonly described as the memoryless property. However, memorylessness does not imply that historical information is irrelevant or that an intelligent agent cannot maintain memory. Instead, it means that the current state sufficiently summarizes the relevant effects of past events. Once this state is established, additional historical information is unnecessary for predicting the next state under the same action.

Mathematically, the Markov Property in a controlled stochastic process is expressed as P(Sₜ₊₁ \| S₀, A₀, \..., Sₜ, Aₜ) = P(Sₜ₊₁ \| Sₜ, Aₜ). Here, Sₜ represents the state at time t, Aₜ represents the selected action, and Sₜ₊₁ represents the subsequent state. This conditional independence significantly simplifies the mathematical representation of sequential interactions between an agent and its environment.

In reinforcement learning, the Markov Property generally extends to both subsequent states and immediate rewards. The joint probability distribution of the next state and reward depends only on the current state and selected action. This relationship is represented by P(Sₜ₊₁, Rₜ₊₁ \| Sₜ, Aₜ), which provides a unified description of environmental dynamics and reward generation without explicitly considering the complete interaction history.

A Markov Process, also known as a Markov Chain, describes a sequence of states satisfying the Markov Property without explicitly incorporating agent-controlled actions. Each state transitions to another state according to a probability distribution. When actions and rewards are introduced into this framework, the resulting mathematical structure becomes a Markov Decision Process (MDP), enabling systematic modeling of decision-making problems.

State representation determines whether an environment satisfies the Markov Property. A state must contain sufficient information to characterize the environmental conditions relevant to future transitions and rewards. An incomplete state representation may cause identical states and actions to produce different conditional outcomes depending on unobserved historical information, thereby violating the assumptions of a Markov Decision Process.

For example, consider a mobile robot navigating an industrial warehouse. Representing its state using only its current position may be insufficient because its future movement also depends on velocity, orientation, steering conditions, and surrounding obstacles. Incorporating these variables into the state representation improves the ability to predict subsequent motion and supports a more accurate Markov approximation of the physical environment.

The FrozenLake environment provides a straightforward example of the Markov Property in classical reinforcement learning. When the environment configuration remains fixed, the agent\'s current grid position and selected movement determine the probability distribution of its next position and reward. The complete sequence of previously visited grid cells is unnecessary for predicting the immediate transition, making tabular state representation appropriate.

The Markov Property applies to both deterministic and stochastic environments. In a deterministic environment, a particular state-action pair produces a uniquely determined next state and reward. In a stochastic environment, the same state-action pair may generate several possible outcomes with different probabilities. Randomness does not violate the Markov Property when these probabilities are independent of earlier history given the current state and action.

Time homogeneity is another important concept associated with Markov modeling. A time-homogeneous environment maintains the same transition probability distribution for a given state-action pair across different time steps. Although time homogeneity is not required by the Markov Property itself, stationary environmental dynamics simplify classical reinforcement learning algorithms. Time-dependent behavior can sometimes be represented by incorporating time into the state.

Real-world environments frequently exhibit partial observability, meaning that an agent cannot directly access all variables defining the underlying environmental state. Sensor limitations, measurement noise, communication delays, and hidden physical conditions may prevent accurate state reconstruction. Under these circumstances, individual observations may not satisfy the Markov Property, even when the underlying environmental dynamics are Markovian.

A Partially Observable Markov Decision Process (POMDP) extends the conventional MDP framework to address incomplete environmental observations. Instead of directly observing the true state, an agent receives observations generated by hidden states. Historical observations, previous actions, and probabilistic state estimation can be used to construct a belief state representing uncertainty about the current environmental conditions.

State augmentation provides a practical approach to improving the Markov characteristics of an environment. Additional variables, previous observations, recent actions, or estimated physical quantities can be incorporated into the state representation. Nevertheless, increasing state dimensionality introduces computational and memory requirements. Effective reinforcement learning therefore requires balancing predictive sufficiency against the complexity of state representation.

The Markov Property establishes the theoretical foundation for value functions and the Bellman Equation. Because future environmental behavior can be characterized using the current state and action, expected cumulative rewards can be decomposed into immediate rewards and expected future values. This recursive relationship enables Dynamic Programming, Temporal Difference Learning, SARSA, and Q-Learning to estimate long-term decision quality efficiently.

In practical reinforcement learning engineering, the validity of the Markov assumption should be evaluated through environmental modeling, transition analysis, and controlled experiments. Developers should investigate whether historical information improves predictions after conditioning on the current state and action. Although exact Markovian behavior is difficult to guarantee in complex physical systems, sufficiently informative state representations can support reliable learning.

Ultimately, the Markov Property transforms sequential decision-making into a mathematically manageable framework by establishing the current state as a sufficient representation of relevant historical information. Understanding this principle is essential for defining states, actions, rewards, transition probabilities, and value functions. It provides the conceptual bridge from multi-armed bandit problems to Markov Decision Processes and Bellman-based optimization.

마르코프 성질(Markov Property)은 강화학습(Reinforcement Learning, RL), 확률 과정(Stochastic Process), 순차적 의사결정 시스템(Sequential Decision-Making System)의 기반이 되는 핵심 수학적 원리이다. 현재 상태가 미래 결과를 예측하는 데 필요한 모든 관련 정보를 포함하고 있다면, 미래 상태의 확률 분포(Probability Distribution)는 이전 상태와 행동의 전체 이력이 아닌 현재 상태(Current State)와 현재 행동(Current Action)에만 의존한다는 것을 의미한다.

이러한 원리는 일반적으로 무기억 성질(Memoryless Property)이라고 설명된다. 그러나 무기억성이 과거 정보가 중요하지 않거나 지능형 에이전트(Intelligent Agent)가 기억을 유지할 수 없다는 것을 의미하지는 않는다. 오히려 현재 상태가 과거 사건의 관련 영향을 충분히 요약하고 있음을 의미한다. 이러한 상태가 확립되면 동일한 행동에 대한 다음 상태를 예측하기 위해 추가적인 과거 정보가 필요하지 않다.

수학적으로 제어된 확률 과정(Controlled Stochastic Process)에서 마르코프 성질은 P(Sₜ₊₁ \| S₀, A₀, \..., Sₜ, Aₜ) = P(Sₜ₊₁ \| Sₜ, Aₜ)로 표현된다. 여기서 Sₜ는 시간 t에서의 상태(State), Aₜ는 선택된 행동(Action), Sₜ₊₁은 다음 상태(Next State)를 나타낸다. 이러한 조건부 독립성(Conditional Independence)은 에이전트와 환경 사이의 순차적 상호작용을 수학적으로 표현하는 과정을 크게 단순화한다.

강화학습에서 마르코프 성질은 일반적으로 다음 상태와 즉각적 보상(Immediate Reward) 모두에 적용된다. 다음 상태와 보상의 결합 확률 분포(Joint Probability Distribution)는 현재 상태와 선택된 행동에만 의존한다. 이러한 관계는 P(Sₜ₊₁, Rₜ₊₁ \| Sₜ, Aₜ)로 표현되며, 전체 상호작용 이력을 명시적으로 고려하지 않고도 환경 동역학(Environmental Dynamics)과 보상 생성(Reward Generation)을 통합적으로 설명할 수 있다.

마르코프 연쇄(Markov Chain)라고도 불리는 마르코프 과정(Markov Process)은 에이전트가 제어하는 행동을 명시적으로 포함하지 않으면서 마르코프 성질을 만족하는 일련의 상태를 설명한다. 각 상태는 확률 분포에 따라 다른 상태로 전이된다. 이러한 프레임워크에 행동과 보상이 도입되면 마르코프 결정 과정(Markov Decision Process, MDP)이라는 수학적 구조가 형성되며, 의사결정 문제를 체계적으로 모델링할 수 있다.

상태 표현(State Representation)은 환경이 마르코프 성질을 만족하는지를 결정한다. 상태는 미래의 상태 전이(State Transition)와 보상에 관련된 환경 조건을 충분히 설명할 수 있는 정보를 포함해야 한다. 불완전한 상태 표현은 관측되지 않은 과거 정보에 따라 동일한 상태와 행동에서도 서로 다른 조건부 결과를 발생시킬 수 있으며, 이로 인해 마르코프 결정 과정의 기본 가정이 위반될 수 있다.

예를 들어, 산업용 창고에서 주행하는 이동 로봇(Mobile Robot)을 고려할 수 있다. 로봇의 현재 위치만으로 상태를 표현하는 것은 충분하지 않을 수 있다. 미래의 움직임은 속도(Velocity), 방향(Orientation), 조향 상태(Steering Condition), 주변 장애물(Surrounding Obstacles)에도 의존하기 때문이다. 이러한 변수를 상태 표현에 포함하면 이후 움직임에 대한 예측 능력이 향상되고, 물리적 환경(Physical Environment)을 더욱 정확하게 마르코프 과정으로 근사할 수 있다.

프로즌레이크(FrozenLake) 환경은 고전적 강화학습(Classical Reinforcement Learning)에서 마르코프 성질을 설명하는 대표적인 예제이다. 환경 구성이 고정되어 있을 때 에이전트의 현재 격자 위치(Grid Position)와 선택된 이동 행동은 다음 위치와 보상의 확률 분포를 결정한다. 즉각적인 상태 전이를 예측하기 위해 이전에 방문했던 모든 격자 셀(Grid Cell)의 순서를 고려할 필요가 없으므로 테이블 기반 상태 표현(Tabular State Representation)이 적합하다.

마르코프 성질은 결정론적 환경(Deterministic Environment)과 확률적 환경(Stochastic Environment) 모두에 적용된다. 결정론적 환경에서는 특정 상태-행동 쌍(State-Action Pair)이 유일하게 결정된 다음 상태와 보상을 생성한다. 확률적 환경에서는 동일한 상태-행동 쌍이 서로 다른 확률을 가진 여러 결과를 생성할 수 있다. 현재 상태와 행동이 주어졌을 때 이러한 확률이 이전 이력과 독립적이라면 무작위성(Randomness)은 마르코프 성질을 위반하지 않는다.

시간 동질성(Time Homogeneity)은 마르코프 모델링(Markov Modeling)과 관련된 또 다른 중요한 개념이다. 시간 동질적 환경은 서로 다른 시간 단계에서도 특정 상태-행동 쌍에 대해 동일한 상태 전이 확률 분포(Transition Probability Distribution)를 유지한다. 시간 동질성이 마르코프 성질 자체의 필수 조건은 아니지만, 정상적 환경 동역학(Stationary Environmental Dynamics)은 고전적 강화학습 알고리즘을 단순화한다. 시간 의존적 행동(Time-Dependent Behavior)은 시간을 상태에 포함함으로써 표현할 수도 있다.

실제 환경(Real-World Environment)은 에이전트가 환경의 실제 상태를 정의하는 모든 변수에 직접 접근할 수 없는 부분 관측성(Partial Observability)을 빈번하게 나타낸다. 센서의 한계(Sensor Limitation), 측정 잡음(Measurement Noise), 통신 지연(Communication Delay), 숨겨진 물리적 조건(Hidden Physical Condition)은 정확한 상태 재구성(State Reconstruction)을 방해할 수 있다. 이러한 상황에서는 실제 환경 동역학이 마르코프 성질을 만족하더라도 개별 관측값은 마르코프 성질을 만족하지 않을 수 있다.

부분 관측 마르코프 결정 과정(Partially Observable Markov Decision Process, POMDP)은 불완전한 환경 관측 문제를 해결하기 위해 기존 마르코프 결정 과정의 프레임워크를 확장한다. 에이전트는 실제 상태를 직접 관측하는 대신 숨겨진 상태(Hidden State)에서 생성된 관측값(Observation)을 수신한다. 과거 관측값, 이전 행동, 확률적 상태 추정(Probabilistic State Estimation)을 활용하여 현재 환경 조건에 대한 불확실성을 표현하는 신념 상태(Belief State)를 구성할 수 있다.

상태 확장(State Augmentation)은 환경의 마르코프 특성을 개선하기 위한 실용적인 접근 방법을 제공한다. 추가적인 변수, 이전 관측값, 최근 행동 또는 추정된 물리량(Estimated Physical Quantity)을 상태 표현에 포함할 수 있다. 그러나 상태 차원(State Dimensionality)이 증가하면 계산 및 메모리 요구사항도 증가한다. 따라서 효과적인 강화학습을 구현하기 위해서는 예측에 필요한 정보의 충분성(Predictive Sufficiency)과 상태 표현의 복잡성(Complexity) 사이에서 균형을 유지해야 한다.

마르코프 성질은 가치 함수(Value Function)와 벨만 방정식(Bellman Equation)의 이론적 기반을 확립한다. 미래 환경의 행동을 현재 상태와 행동을 사용하여 설명할 수 있으므로 기대 누적 보상(Expected Cumulative Reward)을 즉각적 보상과 기대 미래 가치(Expected Future Value)로 분해할 수 있다. 이러한 재귀적 관계(Recursive Relationship)는 동적 계획법(Dynamic Programming), 시간차 학습(Temporal Difference Learning), SARSA, 큐러닝(Q-Learning)이 장기적인 의사결정의 품질을 효율적으로 추정할 수 있도록 한다.

실제 강화학습 엔지니어링(Reinforcement Learning Engineering)에서는 환경 모델링(Environment Modeling), 상태 전이 분석(Transition Analysis), 통제된 실험(Controlled Experiment)을 통해 마르코프 가정(Markov Assumption)의 타당성을 평가해야 한다. 개발자는 현재 상태와 행동을 조건으로 설정한 이후에도 과거 정보가 예측 성능을 향상시키는지를 조사해야 한다. 복잡한 물리적 시스템에서 완전한 마르코프 특성을 보장하기는 어렵지만, 충분한 정보를 포함하는 상태 표현은 신뢰성 높은 학습을 지원할 수 있다.

궁극적으로 마르코프 성질은 현재 상태를 관련 과거 정보의 충분한 표현으로 확립함으로써 순차적 의사결정을 수학적으로 다룰 수 있는 프레임워크로 변환한다. 이러한 원리를 이해하는 것은 상태(State), 행동(Action), 보상(Reward), 상태 전이 확률(Transition Probability), 가치 함수(Value Function)를 정의하는 데 필수적이다. 또한 다중 슬롯머신 문제(Multi-Armed Bandit Problem)에서 마르코프 결정 과정(Markov Decision Process)과 벨만 기반 최적화(Bellman-Based Optimization)로 발전하기 위한 개념적 연결 고리(Conceptual Bridge)를 제공한다.

## 02.01 MDP Definition

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

A Markov Decision Process (MDP) is a mathematical framework for modeling sequential decision-making problems in which an agent interacts with an environment through states, actions, and rewards. Unlike multi-armed bandit problems, an MDP explicitly considers how current decisions influence future environmental conditions. Its primary objective is to identify a decision-making strategy that maximizes expected cumulative rewards over time.

A conventional MDP is defined by the tuple (S, A, P, R, γ), where S represents the state space, A represents the action space, P represents the state transition probability function, R represents the reward function, and γ represents the discount factor. These components collectively describe the environment, available decisions, consequences of actions, and relative importance of immediate and future rewards within a unified mathematical framework.

The fundamental assumption underlying an MDP is the Markov Property. It requires that the probability distribution of the next state and reward depends only on the current state and selected action. Historical information is relevant only through its representation within the current state. This assumption allows complex sequential interactions to be modeled using local transition relationships instead of maintaining complete interaction histories.

The state space represents the collection of all possible environmental configurations relevant to decision-making. A state may describe a physical position, mechanical condition, resource availability, or operational status. State spaces can be discrete or continuous, depending on the characteristics of the environment. Classical tabular reinforcement learning primarily focuses on finite discrete state spaces that permit explicit representation.

The action space defines the collection of decisions available to an agent. Actions influence environmental dynamics and determine the possible transitions between states. In a gridworld environment, actions may include moving upward, downward, leftward, or rightward. In robotic systems, actions may represent velocity commands, steering adjustments, or operational decisions. Available actions may also differ according to the current state.

The reward function provides numerical feedback indicating the immediate consequences of an agent\'s behavior. Rewards may be positive for desirable outcomes, negative for undesirable outcomes, or zero for neutral transitions. A reward can depend on the current state, selected action, and resulting state. Effective reward design is essential because reinforcement learning agents optimize the specified reward objective rather than independently interpreting human intentions.

The interaction between states, actions, and rewards establishes the fundamental reinforcement learning cycle. At time t, an agent observes state Sₜ and selects action Aₜ according to its policy. The environment subsequently generates reward Rₜ₊₁ and transitions to state Sₜ₊₁. This interaction continues until a terminal condition is reached or throughout an ongoing task, producing a sequence of experiences known as a trajectory.

The transition probability function describes how an environment responds to an agent\'s actions. It is commonly expressed as P(s′ \| s, a), representing the probability of transitioning to state s′ when action a is executed in state s. For each valid state-action pair, transition probabilities must be nonnegative and sum to one across all possible subsequent states. These probabilities provide the mathematical foundation for modeling environmental uncertainty.

A more comprehensive representation uses the joint transition and reward distribution p(s′, r \| s, a). This function specifies the probability of simultaneously reaching subsequent state s′ and receiving reward r. The state transition probability can be obtained by summing over possible rewards, while expected rewards can be calculated from the corresponding joint distribution. This formulation accommodates dependencies between transition outcomes and rewards.

Transition dynamics may be deterministic or stochastic. Deterministic transitions produce a uniquely specified subsequent state for each state-action pair, whereas stochastic transitions allow multiple outcomes with different probabilities. For example, a mobile robot may execute an identical movement command under different surface conditions and experience different displacements. An MDP represents such uncertainty through probabilistic transition models.

The discount factor γ determines the relative importance of future rewards and generally ranges from zero to one. A value close to zero emphasizes immediate rewards, while a value close to one increases the influence of long-term consequences. The discounted return is expressed as Gₜ = Rₜ₊₁ + γRₜ₊₂ + γ²Rₜ₊₃ + \..., providing a mathematical objective for evaluating decisions across multiple time steps.

A policy defines the agent\'s decision-making strategy within an MDP. A deterministic policy maps each state to a specific action, whereas a stochastic policy π(a \| s) assigns probabilities to available actions. The policy determines how an agent interacts with the environment and consequently influences the distribution of experienced states and rewards. Reinforcement learning seeks a policy that maximizes expected return under the specified objective.

MDP modeling begins by identifying the system boundaries, operational objectives, relevant state variables, available actions, and reward conditions. Developers must determine whether the selected state representation satisfies the Markov Property and whether the transition dynamics adequately describe environmental behavior. Terminal states, initial state distributions, and episode termination conditions must also be defined when modeling episodic tasks.

The FrozenLake environment in Gymnasium provides a practical example of finite MDP modeling. Each grid cell represents a discrete state, while four directional movements constitute the action space. The environment contains a starting position, traversable frozen surfaces, holes, and a goal. Entering a hole or reaching the goal terminates the episode, and the standard reward structure assigns a positive reward only when the goal is reached.

In FrozenLake, the environment\'s explicit transition model can be accessed through env.unwrapped.P. For each state-action pair, this structure contains possible outcomes represented by transition probability, subsequent state, reward, and termination status. With is_slippery=False, transitions are deterministic, simplifying model inspection. The extracted transition model supports systematic verification and subsequent implementation of Dynamic Programming algorithms.

A correctly formulated MDP establishes the foundation for value functions, Bellman equations, and optimal policy computation. When transition probabilities and reward functions are known, model-based planning can directly evaluate alternative decisions. When these dynamics are unknown, experience-based reinforcement learning can estimate decision quality through sampled interactions. Both approaches rely on a consistent mathematical definition of the decision-making environment.

마르코프 결정 과정(Markov Decision Process, MDP)은 에이전트(Agent)가 상태(State), 행동(Action), 보상(Reward)을 통해 환경(Environment)과 상호작용하는 순차적 의사결정 문제(Sequential Decision-Making Problem)를 모델링하기 위한 수학적 프레임워크이다. 다중 슬롯머신 문제(Multi-Armed Bandit Problem)와 달리 MDP는 현재의 의사결정이 미래의 환경 조건에 미치는 영향을 명시적으로 고려한다. 주요 목적은 시간에 따른 기대 누적 보상(Expected Cumulative Reward)을 최대화하는 의사결정 전략을 식별하는 것이다.

일반적인 마르코프 결정 과정은 튜플(Tuple) (S, A, P, R, γ)로 정의된다. 여기서 S는 상태 공간(State Space), A는 행동 공간(Action Space), P는 상태 전이 확률 함수(State Transition Probability Function), R은 보상 함수(Reward Function), γ는 할인율(Discount Factor)을 나타낸다. 이러한 구성 요소는 환경, 가능한 의사결정, 행동의 결과, 즉각적 보상과 미래 보상의 상대적 중요성을 통합된 수학적 프레임워크 내에서 설명한다.

마르코프 결정 과정의 기반이 되는 핵심 가정은 마르코프 성질(Markov Property)이다. 이는 다음 상태와 보상의 확률 분포(Probability Distribution)가 현재 상태와 선택된 행동에만 의존해야 한다는 것을 의미한다. 과거 정보는 현재 상태에 반영된 형태로만 관련성을 가진다. 이러한 가정을 통해 전체 상호작용 이력을 유지하는 대신 국소적 상태 전이 관계(Local Transition Relationship)를 사용하여 복잡한 순차적 상호작용을 모델링할 수 있다.

상태 공간(State Space)은 의사결정과 관련된 모든 가능한 환경 구성(Environmental Configuration)의 집합을 나타낸다. 상태는 물리적 위치(Physical Position), 기계적 조건(Mechanical Condition), 자원 가용성(Resource Availability), 운영 상태(Operational Status) 등을 설명할 수 있다. 상태 공간은 환경의 특성에 따라 이산적(Discrete)이거나 연속적(Continuous)일 수 있다. 고전적 테이블 기반 강화학습(Classical Tabular Reinforcement Learning)은 명시적 표현이 가능한 유한 이산 상태 공간(Finite Discrete State Space)에 주로 초점을 맞춘다.

행동 공간(Action Space)은 에이전트가 선택할 수 있는 의사결정의 집합을 정의한다. 행동은 환경 동역학(Environmental Dynamics)에 영향을 미치며 상태 사이에서 발생할 수 있는 전이를 결정한다. 격자 세계(Gridworld) 환경에서 행동은 위쪽, 아래쪽, 왼쪽 또는 오른쪽으로 이동하는 것을 포함할 수 있다. 로봇 시스템(Robotic System)에서는 속도 명령(Velocity Command), 조향 조정(Steering Adjustment), 운영 의사결정(Operational Decision) 등을 나타낼 수 있다. 선택 가능한 행동은 현재 상태에 따라 달라질 수도 있다.

보상 함수(Reward Function)는 에이전트 행동의 즉각적인 결과를 나타내는 수치적 피드백(Numerical Feedback)을 제공한다. 바람직한 결과에는 양의 보상(Positive Reward), 바람직하지 않은 결과에는 음의 보상(Negative Reward), 중립적인 상태 전이에는 0의 보상(Zero Reward)이 부여될 수 있다. 보상은 현재 상태, 선택된 행동, 결과 상태에 의존할 수 있다. 강화학습 에이전트는 인간의 의도를 독립적으로 해석하는 것이 아니라 명시된 보상 목표를 최적화하므로 효과적인 보상 설계(Reward Design)가 필수적이다.

상태, 행동, 보상 사이의 상호작용은 강화학습의 기본 순환 구조(Reinforcement Learning Cycle)를 형성한다. 시간 t에서 에이전트는 상태 Sₜ를 관측하고 자신의 정책(Policy)에 따라 행동 Aₜ를 선택한다. 이후 환경은 보상 Rₜ₊₁을 생성하고 상태 Sₜ₊₁로 전이된다. 이러한 상호작용은 종료 조건(Terminal Condition)에 도달할 때까지 또는 지속적 과제(Continuing Task)가 진행되는 동안 반복되며, 궤적(Trajectory)이라고 불리는 일련의 경험을 생성한다.

상태 전이 확률 함수(Transition Probability Function)는 환경이 에이전트의 행동에 어떻게 반응하는지를 설명한다. 일반적으로 P(s′ \| s, a)로 표현되며, 상태 s에서 행동 a를 실행했을 때 상태 s′로 전이될 확률을 나타낸다. 각각의 유효한 상태-행동 쌍(State-Action Pair)에 대해 상태 전이 확률은 음수가 아니어야 하며, 가능한 모든 다음 상태에 대한 확률의 합은 1이어야 한다. 이러한 확률은 환경 불확실성(Environmental Uncertainty)을 모델링하기 위한 수학적 기반을 제공한다.

보다 포괄적인 표현에서는 상태 전이와 보상의 결합 분포(Joint Transition and Reward Distribution)인 p(s′, r \| s, a)를 사용한다. 이 함수는 다음 상태 s′에 도달하는 동시에 보상 r을 받을 확률을 정의한다. 상태 전이 확률은 가능한 보상에 대한 확률을 합산하여 얻을 수 있으며, 기대 보상(Expected Reward)은 해당 결합 분포로부터 계산할 수 있다. 이러한 정식화(Formulation)는 상태 전이 결과와 보상 사이의 의존 관계(Dependency)를 반영할 수 있다.

상태 전이 동역학(Transition Dynamics)은 결정론적(Deterministic)이거나 확률적(Stochastic)일 수 있다. 결정론적 상태 전이에서는 각각의 상태-행동 쌍에 대해 유일하게 지정된 다음 상태가 생성되는 반면, 확률적 상태 전이에서는 서로 다른 확률을 가진 여러 결과가 발생할 수 있다. 예를 들어 이동 로봇(Mobile Robot)이 서로 다른 지면 조건에서 동일한 이동 명령을 실행하더라도 서로 다른 변위(Displacement)가 발생할 수 있다. MDP는 이러한 불확실성을 확률적 상태 전이 모델(Probabilistic Transition Model)을 통해 표현한다.

할인율(Discount Factor) γ는 미래 보상의 상대적 중요성을 결정하며 일반적으로 0에서 1 사이의 값을 가진다. 0에 가까운 값은 즉각적 보상(Immediate Reward)을 강조하는 반면, 1에 가까운 값은 장기적 결과(Long-Term Consequence)의 영향력을 증가시킨다. 할인 누적 보상(Discounted Return)은 Gₜ = Rₜ₊₁ + γRₜ₊₂ + γ²Rₜ₊₃ + \...로 표현되며, 여러 시간 단계에 걸친 의사결정을 평가하기 위한 수학적 목적(Objective)을 제공한다.

정책(Policy)은 마르코프 결정 과정 내에서 에이전트의 의사결정 전략(Decision-Making Strategy)을 정의한다. 결정론적 정책(Deterministic Policy)은 각각의 상태를 특정 행동에 매핑하는 반면, 확률적 정책(Stochastic Policy) π(a \| s)는 선택 가능한 행동에 확률을 할당한다. 정책은 에이전트가 환경과 상호작용하는 방식을 결정하며, 결과적으로 경험하는 상태와 보상의 분포에 영향을 미친다. 강화학습은 명시된 목적에 따라 기대 누적 보상(Expected Return)을 최대화하는 정책을 탐색한다.

마르코프 결정 과정 모델링(MDP Modeling)은 시스템 경계(System Boundary), 운영 목표(Operational Objective), 관련 상태 변수(State Variable), 가능한 행동, 보상 조건(Reward Condition)을 식별하는 것에서 시작된다. 개발자는 선택된 상태 표현(State Representation)이 마르코프 성질을 만족하는지, 상태 전이 동역학이 환경의 행동을 적절하게 설명하는지를 판단해야 한다. 에피소드 기반 과제(Episodic Task)를 모델링할 때에는 종료 상태(Terminal State), 초기 상태 분포(Initial State Distribution), 에피소드 종료 조건(Episode Termination Condition)도 정의해야 한다.

짐나지움(Gymnasium)의 프로즌레이크(FrozenLake) 환경은 유한 마르코프 결정 과정(Finite MDP) 모델링의 실용적인 예제를 제공한다. 각각의 격자 셀(Grid Cell)은 이산 상태(Discrete State)를 나타내며, 네 가지 방향의 이동이 행동 공간을 구성한다. 환경은 시작 위치(Starting Position), 이동 가능한 얼음 표면(Traversable Frozen Surface), 구멍(Hole), 목표 지점(Goal)으로 구성된다. 구멍에 빠지거나 목표 지점에 도달하면 에피소드가 종료되며, 표준 보상 구조(Standard Reward Structure)는 목표 지점에 도달했을 때만 양의 보상을 부여한다.

프로즌레이크(FrozenLake)에서는 env.unwrapped.P를 통해 환경의 명시적 상태 전이 모델(Explicit Transition Model)에 접근할 수 있다. 각각의 상태-행동 쌍에 대해 이러한 구조는 상태 전이 확률(Transition Probability), 다음 상태(Subsequent State), 보상(Reward), 종료 여부(Termination Status)로 표현되는 가능한 결과를 포함한다. is_slippery=False로 설정하면 상태 전이가 결정론적으로 이루어져 모델 분석이 단순해진다. 추출된 상태 전이 모델은 체계적인 검증과 이후 동적 계획법(Dynamic Programming) 알고리즘의 구현을 지원한다.

올바르게 정식화된 마르코프 결정 과정은 가치 함수(Value Function), 벨만 방정식(Bellman Equation), 최적 정책 계산(Optimal Policy Computation)의 기반을 확립한다. 상태 전이 확률과 보상 함수를 알고 있는 경우 모델 기반 계획(Model-Based Planning)을 통해 대안적 의사결정을 직접 평가할 수 있다. 이러한 환경 동역학을 알 수 없는 경우 경험 기반 강화학습(Experience-Based Reinforcement Learning)은 표본화된 상호작용(Sampled Interaction)을 통해 의사결정의 품질을 추정할 수 있다. 두 접근 방법 모두 의사결정 환경에 대한 일관된 수학적 정의를 기반으로 한다.

## 02.02 Value Function

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

A value function is a fundamental mathematical component of reinforcement learning that quantifies the expected long-term benefit of being in a particular state or executing a particular action. Unlike immediate rewards, which describe the direct consequences of individual decisions, value functions incorporate future rewards accumulated through sequential interactions. They enable agents to evaluate decisions according to their long-term consequences.

The mathematical foundation of value functions is the concept of return, which represents the cumulative reward obtained from a particular time step onward. The discounted return is expressed as Gₜ = Rₜ₊₁ + γRₜ₊₂ + γ²Rₜ₊₃ + \..., where γ represents the discount factor. Discounting controls the relative importance of future rewards and can ensure finite returns in continuing tasks with bounded rewards when γ is smaller than one.

Value functions are generally defined relative to a policy because the expected future rewards depend on the agent\'s subsequent behavior. A policy determines which actions are selected in different states and consequently influences future state transitions and reward distributions. Therefore, identical environmental states may possess different values under different policies, even when the underlying environmental dynamics remain unchanged.

The state-value function, commonly represented as Vπ(s), measures the expected return obtained when an agent starts from state s and subsequently follows policy π. It is mathematically defined as Vπ(s) = Eπ[Gₜ \| Sₜ = s]. This function provides a quantitative assessment of the desirability of individual states by integrating possible future trajectories, environmental uncertainty, and the decision-making behavior specified by the policy.

State values are not necessarily determined by the immediate rewards associated with individual states. A state that provides no immediate reward may possess a high value if it enables access to substantial future rewards. Conversely, a state associated with an immediate positive reward may possess a low value if subsequent transitions lead to unfavorable outcomes. This distinction is essential for understanding long-term reinforcement learning objectives.

In a finite Markov Decision Process, the state-value function can be represented using a table containing one numerical value for each state. This representation is particularly suitable for environments with relatively small discrete state spaces. Each table entry summarizes the expected discounted return under a specified policy, allowing developers to examine how the agent evaluates different environmental configurations.

The FrozenLake environment illustrates the interpretation of state values in a grid-based decision-making problem. States located near the goal may have relatively high values when the policy reliably reaches the goal from those positions. States surrounded by hazardous holes may have lower values because of the increased probability of unsuccessful termination. The resulting value distribution reflects both environmental structure and policy effectiveness.

The action-value function, commonly represented as Qπ(s, a), measures the expected return obtained when an agent starts from state s, executes action a, and subsequently follows policy π. Its mathematical definition is Qπ(s, a) = Eπ[Gₜ \| Sₜ = s, Aₜ = a]. Unlike the state-value function, the action-value function explicitly distinguishes between alternative actions available within the same environmental state.

Action values provide a direct mechanism for comparing alternative decisions. When multiple actions are available in a particular state, their corresponding action values indicate the expected long-term consequences of selecting each action. An agent can use this information to favor actions associated with higher expected returns while recognizing that immediate rewards alone may not accurately represent overall decision quality.

The relationship between state-value and action-value functions is determined by the policy\'s action selection probabilities. For a discrete action space, this relationship is expressed as Vπ(s) = Σₐ π(a \| s)Qπ(s, a). The state value is therefore a probability-weighted average of the available action values. Under a deterministic policy, the state value equals the action value associated with the action selected by that policy.

In classical reinforcement learning, action-value functions are frequently represented using a Q-table. Each table entry corresponds to a specific state-action pair and stores its estimated expected return. For example, a FrozenLake environment containing sixteen states and four actions can be represented using a table with sixteen rows and four columns. This structure enables efficient value lookup, comparison, and incremental updating during learning.

The optimal state-value function V\\\*(s) represents the maximum expected return achievable from state s across all admissible policies. Similarly, the optimal action-value function Q\\\*(s, a) represents the maximum expected return obtainable after executing action a in state s and behaving optimally thereafter. These functions establish reference quantities for determining the best achievable performance within a given decision-making environment.

The relationship between optimal state values and optimal action values is expressed as V\\\*(s) = maxₐ Q\\\*(s, a). Once the optimal action-value function has been determined, an optimal policy can be constructed by selecting an action with the highest action value in each state. This relationship explains why action-value estimation is particularly important in reinforcement learning algorithms that seek to discover effective policies without explicit environmental models.

Value functions can be computed or estimated using several classical reinforcement learning approaches. Dynamic Programming calculates values through known transition probabilities and reward functions. Monte Carlo methods estimate values from sampled returns, while Temporal Difference Learning updates estimates using immediate rewards and subsequent value estimates. These approaches differ in their requirements for environmental knowledge and sampled experience.

The recursive structure of value functions establishes the foundation for the Bellman Equation. The expected return from a state or state-action pair can be decomposed into the expected immediate reward and the discounted expected value of subsequent states. This decomposition enables complex long-term decision-making problems to be addressed through repeated local computations rather than explicitly enumerating every possible future trajectory.

Ultimately, state-value and action-value functions provide complementary representations of decision quality. State values evaluate the desirability of environmental conditions under a policy, whereas action values evaluate individual decisions within those conditions. Understanding their mathematical definitions, relationships, and practical representations is essential for policy evaluation, policy improvement, Bellman-based optimization, and subsequent classical reinforcement learning algorithms.

가치 함수(Value Function)는 특정 상태(State)에 있거나 특정 행동(Action)을 실행함으로써 얻을 수 있는 기대 장기적 이익(Expected Long-Term Benefit)을 정량화하는 강화학습(Reinforcement Learning)의 핵심 수학적 구성 요소이다. 개별 의사결정의 직접적인 결과를 설명하는 즉각적 보상(Immediate Reward)과 달리, 가치 함수는 순차적 상호작용(Sequential Interaction)을 통해 누적되는 미래 보상(Future Reward)을 포함한다. 이를 통해 에이전트(Agent)는 장기적 결과에 따라 의사결정을 평가할 수 있다.

가치 함수의 수학적 기반은 특정 시간 단계 이후에 획득하는 누적 보상을 나타내는 누적 보상(Return)의 개념이다. 할인 누적 보상(Discounted Return)은 Gₜ = Rₜ₊₁ + γRₜ₊₂ + γ²Rₜ₊₃ + \...로 표현되며, 여기서 γ는 할인율(Discount Factor)을 나타낸다. 할인(Discounting)은 미래 보상의 상대적 중요성을 조절하며, 보상이 유계(Bounded)이고 γ가 1보다 작은 경우 지속적 과제(Continuing Task)에서 유한한 누적 보상(Finite Return)을 보장할 수 있다.

가치 함수는 일반적으로 정책(Policy)을 기준으로 정의된다. 이는 기대 미래 보상(Expected Future Reward)이 에이전트의 이후 행동에 의존하기 때문이다. 정책은 서로 다른 상태에서 어떤 행동을 선택할지를 결정하며, 결과적으로 미래의 상태 전이(State Transition)와 보상 분포(Reward Distribution)에 영향을 미친다. 따라서 기본적인 환경 동역학(Environmental Dynamics)이 변하지 않더라도 동일한 환경 상태는 서로 다른 정책에 따라 상이한 가치를 가질 수 있다.

상태 가치 함수(State-Value Function)는 일반적으로 Vπ(s)로 표현되며, 에이전트가 상태 s에서 시작하여 이후 정책 π를 따를 때 얻을 수 있는 기대 누적 보상(Expected Return)을 측정한다. 수학적으로는 Vπ(s) = Eπ[Gₜ \| Sₜ = s]로 정의된다. 이 함수는 가능한 미래 궤적(Future Trajectory), 환경 불확실성(Environmental Uncertainty), 정책에 의해 정의된 의사결정 행동을 통합함으로써 개별 상태의 바람직함을 정량적으로 평가한다.

상태 가치(State Value)는 반드시 개별 상태와 관련된 즉각적 보상에 의해 결정되는 것은 아니다. 즉각적인 보상을 제공하지 않는 상태라도 상당한 미래 보상에 접근할 수 있도록 한다면 높은 가치를 가질 수 있다. 반대로 즉각적인 양의 보상(Positive Reward)과 관련된 상태라도 이후의 상태 전이가 바람직하지 않은 결과로 이어진다면 낮은 가치를 가질 수 있다. 이러한 차이를 이해하는 것은 강화학습의 장기적 목표(Long-Term Objective)를 이해하는 데 필수적이다.

유한 마르코프 결정 과정(Finite Markov Decision Process)에서 상태 가치 함수는 각각의 상태에 대해 하나의 수치적 가치를 포함하는 테이블(Table)을 사용하여 표현할 수 있다. 이러한 표현 방식은 상대적으로 작은 이산 상태 공간(Discrete State Space)을 가진 환경에 특히 적합하다. 각 테이블 항목(Table Entry)은 지정된 정책에 따른 기대 할인 누적 보상(Expected Discounted Return)을 요약하며, 개발자가 에이전트의 다양한 환경 구성(Environmental Configuration)에 대한 평가 방식을 분석할 수 있도록 한다.

프로즌레이크(FrozenLake) 환경은 격자 기반 의사결정 문제(Grid-Based Decision-Making Problem)에서 상태 가치의 해석 방법을 보여준다. 정책이 특정 위치에서 목표 지점에 안정적으로 도달할 수 있다면 목표 지점 주변의 상태는 상대적으로 높은 가치를 가질 수 있다. 위험한 구멍(Hazardous Hole)으로 둘러싸인 상태는 실패로 종료될 확률이 높기 때문에 낮은 가치를 가질 수 있다. 결과적으로 형성되는 가치 분포(Value Distribution)는 환경 구조(Environmental Structure)와 정책의 효과성(Policy Effectiveness)을 모두 반영한다.

행동 가치 함수(Action-Value Function)는 일반적으로 Qπ(s, a)로 표현되며, 에이전트가 상태 s에서 시작하여 행동 a를 실행한 후 정책 π를 따를 때 얻을 수 있는 기대 누적 보상을 측정한다. 수학적 정의는 Qπ(s, a) = Eπ[Gₜ \| Sₜ = s, Aₜ = a]이다. 상태 가치 함수와 달리 행동 가치 함수는 동일한 환경 상태 내에서 선택할 수 있는 대안적 행동(Alternative Action)을 명시적으로 구분한다.

행동 가치(Action Value)는 대안적 의사결정을 비교하기 위한 직접적인 메커니즘(Mechanism)을 제공한다. 특정 상태에서 여러 행동을 선택할 수 있는 경우, 각각의 행동 가치는 해당 행동을 선택했을 때 발생할 것으로 기대되는 장기적 결과를 나타낸다. 에이전트는 즉각적 보상만으로 전체 의사결정의 품질(Decision Quality)을 정확하게 표현하기 어려울 수 있다는 점을 고려하면서, 더 높은 기대 누적 보상과 관련된 행동을 우선적으로 선택할 수 있다.

상태 가치 함수와 행동 가치 함수 사이의 관계는 정책의 행동 선택 확률(Action Selection Probability)에 의해 결정된다. 이산 행동 공간(Discrete Action Space)에서 이러한 관계는 Vπ(s) = Σₐ π(a \| s)Qπ(s, a)로 표현된다. 따라서 상태 가치는 선택 가능한 행동 가치들의 확률 가중 평균(Probability-Weighted Average)이다. 결정론적 정책(Deterministic Policy)에서는 상태 가치가 해당 정책에 의해 선택된 행동의 행동 가치와 동일하다.

고전적 강화학습(Classical Reinforcement Learning)에서 행동 가치 함수는 큐 테이블(Q-Table)을 사용하여 빈번하게 표현된다. 각 테이블 항목은 특정 상태-행동 쌍(State-Action Pair)에 대응하며, 추정된 기대 누적 보상을 저장한다. 예를 들어 16개의 상태와 4개의 행동을 포함하는 프로즌레이크(FrozenLake) 환경은 16개의 행(Row)과 4개의 열(Column)을 가진 테이블로 표현할 수 있다. 이러한 구조는 학습 과정에서 효율적인 가치 조회(Value Lookup), 비교(Comparison), 점진적 갱신(Incremental Updating)을 가능하게 한다.

최적 상태 가치 함수(Optimal State-Value Function) V\\\*(s)는 허용 가능한 모든 정책(Admissible Policy)에 걸쳐 상태 s에서 달성할 수 있는 최대 기대 누적 보상을 나타낸다. 마찬가지로 최적 행동 가치 함수(Optimal Action-Value Function) Q\\\*(s, a)는 상태 s에서 행동 a를 실행한 후 최적의 방식으로 행동함으로써 획득할 수 있는 최대 기대 누적 보상을 나타낸다. 이러한 함수는 주어진 의사결정 환경에서 달성할 수 있는 최상의 성능을 결정하기 위한 기준값(Reference Quantity)을 확립한다.

최적 상태 가치(Optimal State Value)와 최적 행동 가치(Optimal Action Value) 사이의 관계는 V\\\*(s) = maxₐ Q\\\*(s, a)로 표현된다. 최적 행동 가치 함수가 결정되면 각 상태에서 가장 높은 행동 가치를 가진 행동을 선택함으로써 최적 정책(Optimal Policy)을 구성할 수 있다. 이러한 관계는 명시적 환경 모델(Explicit Environmental Model) 없이 효과적인 정책을 발견하고자 하는 강화학습 알고리즘에서 행동 가치 추정(Action-Value Estimation)이 특히 중요한 이유를 설명한다.

가치 함수는 다양한 고전적 강화학습 접근 방법을 사용하여 계산하거나 추정할 수 있다. 동적 계획법(Dynamic Programming)은 알려진 상태 전이 확률(Transition Probability)과 보상 함수(Reward Function)를 통해 가치를 계산한다. 몬테카를로 방법(Monte Carlo Method)은 표본화된 누적 보상(Sampled Return)으로부터 가치를 추정하며, 시간차 학습(Temporal Difference Learning)은 즉각적 보상과 다음 상태의 가치 추정값을 사용하여 기존 추정값을 갱신한다. 이러한 접근 방법은 환경에 대한 사전 지식과 표본화된 경험에 대한 요구사항에서 차이를 보인다.

가치 함수의 재귀적 구조(Recursive Structure)는 벨만 방정식(Bellman Equation)의 기반을 확립한다. 특정 상태 또는 상태-행동 쌍에서 얻을 수 있는 기대 누적 보상은 기대 즉각적 보상(Expected Immediate Reward)과 다음 상태의 할인된 기대 가치(Discounted Expected Value)로 분해할 수 있다. 이러한 분해(Decomposition)를 통해 가능한 모든 미래 궤적을 명시적으로 열거하는 대신 반복적인 국소 계산(Local Computation)을 수행하여 복잡한 장기적 의사결정 문제를 해결할 수 있다.

궁극적으로 상태 가치 함수와 행동 가치 함수는 의사결정의 품질에 대한 상호 보완적 표현(Complementary Representation)을 제공한다. 상태 가치는 특정 정책에 따른 환경 조건의 바람직함을 평가하는 반면, 행동 가치는 해당 조건에서 이루어지는 개별 의사결정을 평가한다. 이러한 함수의 수학적 정의(Mathematical Definition), 상호 관계(Relationship), 실용적 표현(Practical Representation)을 이해하는 것은 정책 평가(Policy Evaluation), 정책 개선(Policy Improvement), 벨만 기반 최적화(Bellman-Based Optimization), 이후의 고전적 강화학습 알고리즘을 이해하는 데 필수적이다.

## 02.03 Bellman Equation

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

The Bellman Equation is a fundamental mathematical relationship in reinforcement learning that expresses the value of a state or state-action pair through immediate rewards and the expected values of subsequent states. Developed from the principle of optimality in Dynamic Programming, it transforms complex sequential decision-making problems into recursive mathematical formulations that can be solved through repeated local computations.

The central idea underlying the Bellman Equation is that the expected cumulative reward can be decomposed into two components: the immediate reward received after executing an action and the discounted cumulative reward obtained from subsequent interactions. This relationship is expressed as Gₜ = Rₜ₊₁ + γGₜ₊₁, where Gₜ represents the return at time t and γ represents the discount factor controlling the importance of future rewards.

The Bellman Expectation Equation describes the relationship between value functions when an agent follows a specified policy. Rather than determining the best possible action, this formulation evaluates the expected consequences of the existing decision-making strategy. It incorporates the probabilities of action selection, environmental transitions, and reward generation, providing a mathematical foundation for systematic policy evaluation.

For the state-value function, the Bellman Expectation Equation is expressed as Vπ(s) = Σₐ π(a \| s) Σₛ′,ᵣ p(s′, r \| s, a)[r + γVπ(s′)]. Here, π(a \| s) represents the probability of selecting action a in state s, while p(s′, r \| s, a) represents the joint probability of reaching subsequent state s′ and receiving reward r. The equation calculates the expected value by integrating all possible actions and environmental outcomes.

The action-value form of the Bellman Expectation Equation is expressed as Qπ(s, a) = Σₛ′,ᵣ p(s′, r \| s, a)[r + γΣₐ′ π(a′ \| s′)Qπ(s′, a′)]. This formulation evaluates the expected return associated with executing a specific action and subsequently following the specified policy. Unlike the state-value formulation, it explicitly represents the consequences of individual decisions and their relationships with future action selections.

The Bellman Expectation Equation establishes a system of interdependent relationships among state values. Because the value of each state depends on the values of subsequent states, these relationships can be solved simultaneously or through iterative approximation. For finite Markov Decision Processes, repeated Bellman updates can progressively refine initial value estimates until they approach the true values associated with the evaluated policy.

The Bellman Optimality Equation extends the expectation formulation by replacing policy-dependent action selection with optimization over available actions. Its objective is to determine the maximum expected cumulative reward achievable from each state or state-action pair. This formulation follows the principle that an optimal decision must consider both its immediate consequences and the optimal decisions that can be made afterward.

For the optimal state-value function, the Bellman Optimality Equation is expressed as V\\\*(s) = maxₐ Σₛ′,ᵣ p(s′, r \| s, a)[r + γV\\\*(s′)]. The maximization operation identifies the action that produces the highest expected combination of immediate reward and discounted future value. Environmental uncertainty remains represented through transition probabilities, ensuring that decisions are optimized according to expected outcomes rather than individual favorable events.

The optimal action-value function is defined recursively as Q\\\*(s, a) = Σₛ′,ᵣ p(s′, r \| s, a)[r + γ maxₐ′ Q\\\*(s′, a′)]. This equation evaluates the consequences of executing action a in state s while assuming optimal action selection in subsequent states. It establishes the theoretical foundation for Q-Learning, which estimates optimal action values from sampled transitions without requiring an explicitly available transition model.

The primary distinction between the expectation and optimality formulations concerns how future actions are evaluated. The expectation formulation computes a probability-weighted average according to an existing policy, whereas the optimality formulation selects the action with the highest expected value. Consequently, the former supports policy evaluation, while the latter supports optimal value computation and the construction of improved decision-making strategies.

A Bellman backup is the computational operation that updates a value estimate using immediate rewards and subsequent value estimates. In model-based reinforcement learning, a full backup considers all possible transition outcomes and their associated probabilities. In sample-based learning, individual observed transitions provide approximate backup targets. These operations form the computational foundation of numerous classical reinforcement learning algorithms.

Implementing Bellman equations in Python requires a consistent representation of states, actions, transition probabilities, rewards, and termination conditions. In a finite discrete environment, state values can be stored in a one-dimensional NumPy array, while action values can be represented using a two-dimensional array. The transition model provides the information necessary to calculate expected returns for each available state-action pair.

The FrozenLake environment in Gymnasium provides an accessible platform for implementing Bellman computations. Its transition model, available through env.unwrapped.P, stores possible outcomes as tuples containing transition probability, subsequent state, reward, and termination status. A Bellman backup iterates through these outcomes and accumulates probability-weighted immediate rewards and discounted subsequent values, excluding future values after termination.

For policy evaluation, the implementation calculates an expected backup for each action and combines these results using the policy\'s action probabilities. For optimal value computation, the implementation evaluates all available actions and selects the maximum backup value. Maintaining separate arrays for current and updated values enables synchronous Bellman updates, while tracking the maximum absolute value difference provides a practical convergence criterion.

Under standard finite discounted MDP assumptions with γ smaller than one, Bellman expectation and optimality operators are contractions in the maximum norm. Repeated applications therefore converge toward their respective unique fixed points. For undiscounted episodic tasks, convergence requires additional conditions. Terminal transitions must also be distinguished from external time-limit truncations to prevent incorrect treatment of future returns.

The Bellman Equation provides a unified theoretical and computational foundation for policy evaluation, policy improvement, Value Iteration, Policy Iteration, and subsequent sample-based reinforcement learning methods. Understanding its expectation and optimality formulations, together with their practical implementation in finite environments, establishes the necessary foundation for Dynamic Programming and the systematic development of effective sequential decision-making policies.

벨만 방정식(Bellman Equation)은 상태(State) 또는 상태-행동 쌍(State-Action Pair)의 가치를 즉각적 보상(Immediate Reward)과 다음 상태의 기대 가치(Expected Value)를 통해 표현하는 강화학습(Reinforcement Learning)의 핵심 수학적 관계이다. 동적 계획법(Dynamic Programming)의 최적성 원리(Principle of Optimality)에서 발전한 벨만 방정식은 복잡한 순차적 의사결정 문제(Sequential Decision-Making Problem)를 반복적인 국소 계산(Local Computation)을 통해 해결할 수 있는 재귀적 수학 구조(Recursive Mathematical Formulation)로 변환한다.

벨만 방정식의 핵심 개념은 기대 누적 보상(Expected Cumulative Reward)을 두 가지 구성 요소로 분해할 수 있다는 것이다. 첫 번째는 행동을 실행한 직후에 받는 즉각적 보상이며, 두 번째는 이후의 상호작용을 통해 획득하는 할인 누적 보상(Discounted Return)이다. 이러한 관계는 Gₜ = Rₜ₊₁ + γGₜ₊₁로 표현된다. 여기서 Gₜ는 시간 t에서의 누적 보상(Return)을 나타내며, γ는 미래 보상의 중요성을 조절하는 할인율(Discount Factor)을 나타낸다.

벨만 기대 방정식(Bellman Expectation Equation)은 에이전트(Agent)가 지정된 정책(Policy)을 따를 때 가치 함수(Value Function) 사이의 관계를 설명한다. 이 정식화(Formulation)는 가능한 최상의 행동을 결정하는 대신 기존 의사결정 전략(Decision-Making Strategy)의 기대 결과를 평가한다. 행동 선택 확률(Action Selection Probability), 환경 상태 전이(Environmental Transition), 보상 생성(Reward Generation)을 통합하여 체계적인 정책 평가(Policy Evaluation)를 위한 수학적 기반을 제공한다.

상태 가치 함수(State-Value Function)에 대한 벨만 기대 방정식은 Vπ(s) = Σₐ π(a \| s) Σₛ′,ᵣ p(s′, r \| s, a)[r + γVπ(s′)]로 표현된다. 여기서 π(a \| s)는 상태 s에서 행동 a를 선택할 확률을 나타내며, p(s′, r \| s, a)는 다음 상태 s′에 도달하면서 보상 r을 받을 결합 확률(Joint Probability)을 나타낸다. 이 방정식은 가능한 모든 행동과 환경 결과(Environmental Outcome)를 통합하여 기대 가치(Expected Value)를 계산한다.

행동 가치 함수(Action-Value Function)에 대한 벨만 기대 방정식은 Qπ(s, a) = Σₛ′,ᵣ p(s′, r \| s, a)[r + γΣₐ′ π(a′ \| s′)Qπ(s′, a′)]로 표현된다. 이러한 정식화는 특정 행동을 실행한 후 지정된 정책을 따를 때 획득할 수 있는 기대 누적 보상을 평가한다. 상태 가치 정식화(State-Value Formulation)와 달리 개별 의사결정의 결과와 미래 행동 선택(Future Action Selection) 사이의 관계를 명시적으로 표현한다.

벨만 기대 방정식은 상태 가치(State Value) 사이의 상호 의존적 관계(Interdependent Relationship)를 형성한다. 각 상태의 가치는 다음 상태의 가치에 의존하므로 이러한 관계는 연립 방정식으로 동시에 해결하거나 반복적 근사(Iterative Approximation)를 통해 해결할 수 있다. 유한 마르코프 결정 과정(Finite Markov Decision Process)에서는 반복적인 벨만 갱신(Bellman Update)을 통해 초기 가치 추정값(Value Estimate)을 점진적으로 개선하여 평가 대상 정책의 실제 가치(True Value)에 접근할 수 있다.

벨만 최적 방정식(Bellman Optimality Equation)은 정책에 의존하는 행동 선택을 가능한 행동에 대한 최적화(Optimization)로 대체함으로써 기대 형태(Expectation Form)를 확장한다. 그 목적은 각각의 상태 또는 상태-행동 쌍에서 달성할 수 있는 최대 기대 누적 보상(Maximum Expected Cumulative Reward)을 결정하는 것이다. 이러한 정식화는 최적 의사결정(Optimal Decision)이 즉각적인 결과뿐만 아니라 이후에 수행할 수 있는 최적의 의사결정도 함께 고려해야 한다는 원리를 따른다.

최적 상태 가치 함수(Optimal State-Value Function)에 대한 벨만 최적 방정식은 V\\\*(s) = maxₐ Σₛ′,ᵣ p(s′, r \| s, a)[r + γV\\\*(s′)]로 표현된다. 최대화 연산(Maximization Operation)은 즉각적 보상과 할인된 미래 가치(Discounted Future Value)의 기대 합이 가장 높은 행동을 식별한다. 환경 불확실성(Environmental Uncertainty)은 상태 전이 확률(Transition Probability)을 통해 계속 표현되므로, 개별적으로 유리한 사건이 아닌 기대 결과(Expected Outcome)를 기준으로 의사결정이 최적화된다.

최적 행동 가치 함수(Optimal Action-Value Function)는 Q\\\*(s, a) = Σₛ′,ᵣ p(s′, r \| s, a)[r + γ maxₐ′ Q\\\*(s′, a′)]로 재귀적으로 정의된다. 이 방정식은 이후 상태에서 최적 행동 선택(Optimal Action Selection)이 이루어진다고 가정하면서 상태 s에서 행동 a를 실행하는 결과를 평가한다. 이는 명시적으로 제공되는 상태 전이 모델(Transition Model) 없이 표본화된 상태 전이(Sampled Transition)로부터 최적 행동 가치를 추정하는 큐러닝(Q-Learning)의 이론적 기반을 확립한다.

기대 형태(Expectation Form)와 최적 형태(Optimality Form)의 주요 차이점은 미래 행동을 평가하는 방식에 있다. 기대 형태는 기존 정책에 따라 확률 가중 평균(Probability-Weighted Average)을 계산하는 반면, 최적 형태는 가장 높은 기대 가치를 가진 행동을 선택한다. 따라서 전자는 정책 평가(Policy Evaluation)를 지원하며, 후자는 최적 가치 계산(Optimal Value Computation)과 개선된 의사결정 전략(Improved Decision-Making Strategy)의 구성을 지원한다.

벨만 백업(Bellman Backup)은 즉각적 보상과 다음 상태의 가치 추정값을 사용하여 기존 가치 추정값을 갱신하는 계산 연산(Computational Operation)이다. 모델 기반 강화학습(Model-Based Reinforcement Learning)에서 전체 백업(Full Backup)은 가능한 모든 상태 전이 결과와 관련 확률을 고려한다. 표본 기반 학습(Sample-Based Learning)에서는 개별적으로 관측된 상태 전이가 근사 백업 목표값(Approximate Backup Target)을 제공한다. 이러한 연산은 다양한 고전적 강화학습 알고리즘의 계산적 기반을 형성한다.

파이썬(Python)에서 벨만 방정식을 구현하려면 상태, 행동, 상태 전이 확률, 보상, 종료 조건(Termination Condition)에 대한 일관된 표현(Consistent Representation)이 필요하다. 유한 이산 환경(Finite Discrete Environment)에서 상태 가치는 일차원 넘파이 배열(One-Dimensional NumPy Array)에 저장할 수 있으며, 행동 가치는 이차원 배열(Two-Dimensional Array)을 사용하여 표현할 수 있다. 상태 전이 모델은 각각의 가능한 상태-행동 쌍에 대한 기대 누적 보상을 계산하는 데 필요한 정보를 제공한다.

짐나지움(Gymnasium)의 프로즌레이크(FrozenLake) 환경은 벨만 계산(Bellman Computation)을 구현하기 위한 접근성 높은 플랫폼을 제공한다. env.unwrapped.P를 통해 접근할 수 있는 상태 전이 모델은 가능한 결과를 상태 전이 확률, 다음 상태(Subsequent State), 보상, 종료 여부(Termination Status)를 포함하는 튜플(Tuple) 형태로 저장한다. 벨만 백업은 이러한 결과를 반복적으로 처리하면서 확률 가중 즉각적 보상과 할인된 다음 상태의 가치를 누적하며, 종료 이후의 미래 가치는 계산에서 제외한다.

정책 평가를 구현할 때에는 각 행동에 대한 기대 백업(Expected Backup)을 계산하고 정책의 행동 선택 확률을 사용하여 결과를 결합한다. 최적 가치 계산을 구현할 때에는 선택 가능한 모든 행동을 평가하고 최대 백업 가치(Maximum Backup Value)를 선택한다. 현재 가치와 갱신된 가치를 별도의 배열로 유지하면 동기식 벨만 갱신(Synchronous Bellman Update)을 수행할 수 있으며, 가치 차이의 최대 절댓값(Maximum Absolute Value Difference)을 추적함으로써 실용적인 수렴 기준(Convergence Criterion)을 설정할 수 있다.

할인율 γ가 1보다 작은 표준 유한 할인 마르코프 결정 과정(Finite Discounted MDP)의 가정에서 벨만 기대 연산자(Bellman Expectation Operator)와 벨만 최적 연산자(Bellman Optimality Operator)는 최대 노름(Maximum Norm)에 대한 수축 사상(Contraction Mapping)이다. 따라서 이러한 연산자를 반복적으로 적용하면 각각의 고유한 고정점(Unique Fixed Point)으로 수렴한다. 할인되지 않는 에피소드 기반 과제(Undiscounted Episodic Task)에서는 수렴을 위해 추가적인 조건이 필요하다. 또한 미래 누적 보상을 잘못 처리하지 않도록 종료 상태 전이(Terminal Transition)와 외부 시간 제한에 의한 중단(Time-Limit Truncation)을 구분해야 한다.

벨만 방정식은 정책 평가(Policy Evaluation), 정책 개선(Policy Improvement), 가치 반복법(Value Iteration), 정책 반복법(Policy Iteration), 이후의 표본 기반 강화학습 방법(Sample-Based Reinforcement Learning Method)을 위한 통합된 이론적·계산적 기반(Theoretical and Computational Foundation)을 제공한다. 벨만 방정식의 기대 형태와 최적 형태를 이해하고 유한 환경에서의 실용적인 구현 방법을 습득하는 것은 동적 계획법(Dynamic Programming)과 효과적인 순차적 의사결정 정책(Sequential Decision-Making Policy)의 체계적인 개발에 필요한 기반을 확립한다.

## 02.04 Gridworld Example [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Gridworld is a fundamental experimental environment in classical reinforcement learning that provides a structured representation of sequential decision-making problems. It consists of a two-dimensional grid containing discrete states through which an agent navigates by executing predefined actions. Its relatively simple structure enables systematic investigation of Markov Decision Processes, value functions, transition dynamics, and Bellman equations.

Each cell in a Gridworld environment represents a distinct state, while directional movements define the available actions. The environment may contain starting positions, goal states, obstacles, hazardous regions, and ordinary traversable cells. By assigning transition rules and numerical rewards to these elements, Gridworld establishes a complete decision-making environment in which an agent must discover an effective strategy for achieving its objective.

Gridworld can be formally represented as a Markov Decision Process using the tuple (S, A, P, R, γ). The state space contains all grid positions, the action space specifies possible movements, the transition function determines subsequent positions, and the reward function evaluates transition outcomes. The discount factor controls the relative importance of future rewards, allowing different long-term decision-making objectives to be investigated.

The FrozenLake environment provided by Gymnasium is a representative implementation of Gridworld. It models an agent navigating a frozen surface containing safe cells and hazardous holes while attempting to reach a designated goal. The standard environment supports 4×4 and 8×8 grid configurations, containing sixteen and sixty-four discrete states, respectively. These configurations provide different levels of complexity for classical reinforcement learning experiments.

FrozenLake represents each grid position using an integer state identifier. For a grid containing W columns, the state corresponding to row r and column c is calculated as s = rW + c. This representation converts two-dimensional spatial positions into one-dimensional numerical indices, allowing state-value functions and action-value functions to be efficiently stored and manipulated using arrays without requiring complex spatial data structures.

The standard FrozenLake action space consists of four discrete actions represented by integer identifiers. Action 0 corresponds to moving left, action 1 to moving down, action 2 to moving right, and action 3 to moving up. When an action attempts to move the agent beyond the grid boundary, its position remains unchanged. Entering a hole or reaching the goal terminates the episode, establishing clearly defined environmental transition rules.

For the foundational experiments in this chapter, FrozenLake is configured with is_slippery=False, producing deterministic state transitions. Under this configuration, each valid state-action pair leads to a uniquely determined subsequent state. Removing movement uncertainty simplifies the verification of Bellman computations and enables developers to distinguish algorithmic implementation errors from variations caused by stochastic environmental behavior.

The standard FrozenLake reward function assigns a reward of one when the agent reaches the goal and zero for other transitions. Entering a hazardous hole terminates the episode without providing a positive reward. Although this sparse reward structure appears simple, it requires the agent to evaluate sequences of actions rather than relying on immediate feedback. With discounting, shorter successful trajectories generally receive higher returns than longer successful trajectories.

Gymnasium provides direct access to the FrozenLake transition model through env.unwrapped.P. This data structure associates each state-action pair with a collection of possible outcomes containing transition probability, subsequent state, reward, and termination status. In deterministic configurations, each pair has a single outcome with probability one. The explicit model enables direct calculation of Bellman expectation and optimality backups.

A practical Python implementation begins by creating the environment with gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False). The numbers of states and actions are obtained from env.observation_space.n and env.action_space.n. State values can then be initialized using a one-dimensional NumPy array, while a two-dimensional array stores action values or policy probabilities for every possible state-action pair.

The Bellman Expectation Equation can be demonstrated by defining a uniform random policy that assigns a probability of 0.25 to each of the four actions. For every nonterminal state, the expected value is calculated by combining immediate rewards and discounted subsequent state values according to the policy and transition probabilities. Repeated updates progressively propagate information about the goal throughout the reachable regions of the grid.

The Bellman Optimality Equation can be implemented by evaluating all four actions for each nonterminal state and selecting the highest expected backup value. Starting with zero-initialized values, repeated synchronous updates propagate positive values backward from transitions that reach the goal. When the discount factor is between zero and one, states closer to the goal along safe routes generally acquire higher optimal values than more distant states.

An optimal policy can be extracted by calculating action values from the converged optimal state-value function. For each nonterminal state, the action with the highest expected combination of immediate reward and discounted subsequent value is selected. When several actions have identical optimal values, any maximizing action can be selected. The resulting policy directs the agent toward the goal while avoiding hazardous terminal states whenever possible.

Comparing the 4×4 and 8×8 FrozenLake configurations demonstrates how state-space expansion affects computational requirements. The corresponding state-value arrays contain sixteen and sixty-four entries, while action-value tables contain sixty-four and two hundred fifty-six entries. Larger grids generally require additional Bellman updates for reward information to propagate across longer routes, illustrating the relationship between environmental scale and planning complexity.

Experimental validation should examine transition correctness, terminal-state handling, value convergence, and policy execution. Developers can track the maximum absolute difference between consecutive value arrays and stop iterative updates when this difference falls below a predefined tolerance. Executing the extracted policy from the initial state provides an additional check of whether the computed values produce successful navigation under the specified deterministic conditions.

Gridworld provides a practical bridge between mathematical reinforcement learning formulations and executable algorithms. By combining explicit transition models, discrete state representations, sparse rewards, and deterministic environmental dynamics, FrozenLake enables controlled verification of value functions and Bellman equations. These experiments establish a reusable foundation for subsequent Policy Evaluation, Policy Iteration, Value Iteration, Monte Carlo methods, and Temporal Difference Learning.

격자 세계(Gridworld)는 순차적 의사결정 문제(Sequential Decision-Making Problem)를 구조적으로 표현하는 고전적 강화학습(Classical Reinforcement Learning)의 기본적인 실험 환경이다. 이는 이산 상태(Discrete State)를 포함하는 이차원 격자(Two-Dimensional Grid)로 구성되며, 에이전트(Agent)는 사전에 정의된 행동(Action)을 실행하면서 격자 내부를 이동한다. 상대적으로 단순한 구조를 통해 마르코프 결정 과정(Markov Decision Process), 가치 함수(Value Function), 상태 전이 동역학(Transition Dynamics), 벨만 방정식(Bellman Equation)을 체계적으로 연구할 수 있다.

격자 세계 환경의 각 셀(Cell)은 독립적인 상태(State)를 나타내며, 방향 이동(Directional Movement)은 선택 가능한 행동을 정의한다. 환경은 시작 위치(Starting Position), 목표 상태(Goal State), 장애물(Obstacle), 위험 영역(Hazardous Region), 일반적인 이동 가능 셀(Traversable Cell)을 포함할 수 있다. 이러한 요소에 상태 전이 규칙(Transition Rule)과 수치적 보상(Numerical Reward)을 할당함으로써 격자 세계는 에이전트가 목표를 달성하기 위한 효과적인 전략을 발견해야 하는 완전한 의사결정 환경(Decision-Making Environment)을 구성한다.

격자 세계는 튜플(Tuple) (S, A, P, R, γ)을 사용하여 마르코프 결정 과정으로 정식화할 수 있다. 상태 공간(State Space)은 모든 격자 위치를 포함하며, 행동 공간(Action Space)은 가능한 이동을 정의한다. 상태 전이 함수(Transition Function)는 다음 위치를 결정하고, 보상 함수(Reward Function)는 상태 전이 결과를 평가한다. 할인율(Discount Factor)은 미래 보상의 상대적 중요성을 조절하여 다양한 장기적 의사결정 목표(Long-Term Decision-Making Objective)를 연구할 수 있도록 한다.

짐나지움(Gymnasium)에서 제공하는 프로즌레이크(FrozenLake) 환경은 격자 세계의 대표적인 구현 사례이다. 이는 안전한 셀(Safe Cell)과 위험한 구멍(Hazardous Hole)이 포함된 얼어붙은 표면에서 에이전트가 지정된 목표 지점에 도달하기 위해 이동하는 과정을 모델링한다. 표준 환경은 각각 16개와 64개의 이산 상태를 포함하는 4×4 및 8×8 격자 구성(Grid Configuration)을 지원한다. 이러한 구성은 고전적 강화학습 실험을 위한 서로 다른 수준의 복잡성(Complexity)을 제공한다.

프로즌레이크는 각각의 격자 위치를 정수형 상태 식별자(Integer State Identifier)를 사용하여 표현한다. W개의 열(Column)을 포함하는 격자에서 행 r과 열 c에 대응하는 상태는 s = rW + c로 계산된다. 이러한 표현 방식은 이차원 공간 위치(Two-Dimensional Spatial Position)를 일차원 수치 인덱스(One-Dimensional Numerical Index)로 변환한다. 이를 통해 복잡한 공간 데이터 구조(Spatial Data Structure) 없이 배열(Array)을 사용하여 상태 가치 함수(State-Value Function)와 행동 가치 함수(Action-Value Function)를 효율적으로 저장하고 조작할 수 있다.

표준 프로즌레이크의 행동 공간은 정수형 식별자로 표현되는 네 가지 이산 행동(Discrete Action)으로 구성된다. 행동 0은 왼쪽 이동, 행동 1은 아래쪽 이동, 행동 2는 오른쪽 이동, 행동 3은 위쪽 이동에 해당한다. 행동이 에이전트를 격자 경계(Grid Boundary) 밖으로 이동시키려고 하면 에이전트의 위치는 변경되지 않는다. 구멍에 빠지거나 목표 지점에 도달하면 에피소드(Episode)가 종료되며, 이를 통해 명확하게 정의된 환경 상태 전이 규칙(Environmental Transition Rule)이 확립된다.

본 장의 기초 실험(Foundational Experiment)에서는 프로즌레이크를 is_slippery=False로 설정하여 결정론적 상태 전이(Deterministic State Transition)가 발생하도록 구성한다. 이러한 설정에서는 각각의 유효한 상태-행동 쌍(State-Action Pair)이 유일하게 결정된 다음 상태로 이어진다. 이동 불확실성(Movement Uncertainty)을 제거하면 벨만 계산(Bellman Computation)의 검증이 단순해지며, 개발자는 알고리즘 구현 오류(Algorithmic Implementation Error)와 확률적 환경 행동(Stochastic Environmental Behavior)에 의해 발생하는 변동을 구분할 수 있다.

표준 프로즌레이크의 보상 함수는 에이전트가 목표 지점에 도달하면 1의 보상을 할당하고, 다른 상태 전이에는 0의 보상을 할당한다. 위험한 구멍에 빠지면 양의 보상(Positive Reward)을 제공하지 않고 에피소드가 종료된다. 이러한 희소 보상 구조(Sparse Reward Structure)는 단순해 보이지만, 에이전트가 즉각적 피드백(Immediate Feedback)에 의존하는 대신 일련의 행동을 평가하도록 요구한다. 할인을 적용하면 일반적으로 짧은 성공 궤적(Successful Trajectory)이 긴 성공 궤적보다 높은 누적 보상(Return)을 획득한다.

짐나지움은 env.unwrapped.P를 통해 프로즌레이크의 상태 전이 모델(Transition Model)에 직접 접근할 수 있도록 지원한다. 이러한 데이터 구조(Data Structure)는 각각의 상태-행동 쌍을 상태 전이 확률(Transition Probability), 다음 상태(Subsequent State), 보상(Reward), 종료 여부(Termination Status)를 포함하는 가능한 결과의 집합과 연결한다. 결정론적 구성(Deterministic Configuration)에서는 각 쌍이 확률 1을 가진 단일 결과를 갖는다. 이러한 명시적 모델(Explicit Model)은 벨만 기대 백업(Bellman Expectation Backup)과 벨만 최적 백업(Bellman Optimality Backup)을 직접 계산할 수 있도록 한다.

실용적인 파이썬(Python) 구현은 gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)를 사용하여 환경을 생성하는 것에서 시작된다. 상태의 수와 행동의 수는 각각 env.observation_space.n과 env.action_space.n을 통해 획득한다. 이후 상태 가치는 일차원 넘파이 배열(One-Dimensional NumPy Array)을 사용하여 초기화할 수 있으며, 이차원 배열(Two-Dimensional Array)은 가능한 모든 상태-행동 쌍에 대한 행동 가치(Action Value) 또는 정책 확률(Policy Probability)을 저장한다.

벨만 기대 방정식(Bellman Expectation Equation)은 네 가지 행동 각각에 0.25의 확률을 할당하는 균등 무작위 정책(Uniform Random Policy)을 정의함으로써 실험할 수 있다. 각각의 비종료 상태(Nonterminal State)에 대해 정책과 상태 전이 확률에 따라 즉각적 보상과 할인된 다음 상태의 가치(Discounted Subsequent State Value)를 결합하여 기대 가치를 계산한다. 반복적인 갱신(Iterative Update)은 목표 지점에 대한 정보를 격자 내부의 도달 가능한 영역(Reachable Region) 전체로 점진적으로 전파한다.

벨만 최적 방정식(Bellman Optimality Equation)은 각각의 비종료 상태에서 네 가지 행동을 모두 평가하고 가장 높은 기대 백업 가치(Expected Backup Value)를 선택함으로써 구현할 수 있다. 0으로 초기화된 가치(Zero-Initialized Value)에서 시작하여 반복적인 동기식 갱신(Synchronous Update)을 수행하면 목표 지점에 도달하는 상태 전이로부터 양의 가치(Positive Value)가 역방향으로 전파된다. 할인율이 0과 1 사이에 있는 경우, 안전한 경로를 따라 목표 지점에 가까운 상태는 일반적으로 더 멀리 떨어진 상태보다 높은 최적 가치(Optimal Value)를 획득한다.

최적 정책(Optimal Policy)은 수렴된 최적 상태 가치 함수(Converged Optimal State-Value Function)로부터 행동 가치를 계산하여 추출할 수 있다. 각각의 비종료 상태에서 즉각적 보상과 할인된 다음 상태 가치의 기대 합이 가장 높은 행동을 선택한다. 여러 행동이 동일한 최적 가치를 가지는 경우에는 최대 가치를 제공하는 행동 중 하나를 선택할 수 있다. 결과적으로 생성된 정책은 가능한 경우 위험한 종료 상태(Hazardous Terminal State)를 회피하면서 에이전트가 목표 지점으로 이동하도록 유도한다.

4×4 및 8×8 프로즌레이크 구성을 비교하면 상태 공간 확장(State-Space Expansion)이 계산 요구사항(Computational Requirement)에 어떠한 영향을 미치는지 확인할 수 있다. 각각의 상태 가치 배열(State-Value Array)은 16개와 64개의 항목을 포함하며, 행동 가치 테이블(Action-Value Table)은 64개와 256개의 항목을 포함한다. 더 큰 격자에서는 보상 정보(Reward Information)가 더 긴 경로를 따라 전파되기 위해 일반적으로 추가적인 벨만 갱신이 필요하다. 이는 환경 규모(Environmental Scale)와 계획 복잡성(Planning Complexity) 사이의 관계를 보여준다.

실험적 검증(Experimental Validation)에서는 상태 전이의 정확성(Transition Correctness), 종료 상태 처리(Terminal-State Handling), 가치 수렴(Value Convergence), 정책 실행(Policy Execution)을 검토해야 한다. 개발자는 연속된 가치 배열 사이의 최대 절댓값 차이(Maximum Absolute Difference)를 추적하고, 이러한 차이가 사전에 정의된 허용 오차(Predefined Tolerance)보다 작아지면 반복 갱신을 종료할 수 있다. 초기 상태에서 추출된 정책을 실행하면 계산된 가치가 지정된 결정론적 조건에서 성공적인 경로 탐색(Successful Navigation)을 수행하도록 하는지 추가적으로 검증할 수 있다.

격자 세계는 수학적 강화학습 정식화(Mathematical Reinforcement Learning Formulation)와 실행 가능한 알고리즘(Executable Algorithm)을 연결하는 실용적인 가교 역할을 수행한다. 명시적 상태 전이 모델, 이산 상태 표현(Discrete State Representation), 희소 보상(Sparse Reward), 결정론적 환경 동역학(Deterministic Environmental Dynamics)을 결합함으로써 프로즌레이크는 가치 함수와 벨만 방정식에 대한 통제된 검증(Controlled Verification)을 가능하게 한다. 이러한 실험은 이후의 정책 평가(Policy Evaluation), 정책 반복법(Policy Iteration), 가치 반복법(Value Iteration), 몬테카를로 방법(Monte Carlo Method), 시간차 학습(Temporal Difference Learning)을 위한 재사용 가능한 기반(Reusable Foundation)을 확립한다.

## 02.05 MDP in Real Systems

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Markov Decision Processes provide a systematic mathematical framework for representing sequential decision-making problems in real-world systems. Unlike simplified experimental environments, practical applications involve complex operational conditions, uncertain environmental dynamics, incomplete observations, and multiple competing objectives. The MDP framework organizes these challenges into states, actions, transition probabilities, rewards, and long-term performance objectives.

The application of an MDP to a real system begins with identifying the decision-making problem and establishing appropriate system boundaries. Engineers must determine which environmental variables influence operational outcomes, which decisions can be controlled, and which external factors introduce uncertainty. A well-defined MDP separates controllable actions from environmental dynamics while preserving the information required for effective sequential decision-making.

State representation is one of the most important considerations when constructing practical MDP models. In autonomous mobile robots, a state may include position, orientation, velocity, battery capacity, payload status, obstacle proximity, and mission progress. The selected variables should provide sufficient information to predict subsequent system behavior without requiring the complete history of previous observations and actions.

Real-world systems frequently contain continuous state variables that cannot be represented directly using small discrete tables. State discretization provides a practical approach by dividing continuous measurements into finite intervals or operational categories. For example, battery capacity can be classified into several charge levels, while robot velocity can be divided into stationary, low-speed, and normal-speed operating conditions.

Action representation must reflect the actual capabilities and operational constraints of the physical system. An autonomous robot may select actions such as moving forward, changing direction, reducing velocity, stopping, returning to a charging station, or requesting human assistance. Each action should have clearly defined execution conditions and expected consequences, ensuring consistency between mathematical decisions and physical operations.

Transition probabilities describe how real systems evolve after particular actions are executed. Unlike deterministic Gridworld environments, physical systems frequently exhibit stochastic behavior caused by sensor noise, mechanical variations, environmental disturbances, and unpredictable human activities. Transition models can be estimated from historical operational records, controlled experiments, simulation environments, or engineering knowledge.

Reward engineering translates operational objectives into numerical feedback that guides sequential decision-making. In industrial robotics, positive rewards may represent successful mission completion, efficient transportation, or accurate positioning, while negative rewards may represent excessive energy consumption, operational delays, or unsuccessful navigation. Reward functions must balance competing objectives without encouraging undesirable behavior.

Safety requirements introduce additional considerations that cannot always be addressed through reward penalties alone. Physical systems must comply with operational boundaries, collision avoidance requirements, equipment limitations, and emergency procedures. Constrained Markov Decision Processes extend conventional formulations by incorporating explicit constraints, while independent safety mechanisms can prevent unacceptable actions during execution.

The discount factor determines how a real system balances immediate operational benefits against future consequences. A relatively high discount factor encourages decisions that preserve long-term performance, such as maintaining sufficient battery capacity or reducing unnecessary mechanical stress. Lower discount factors emphasize immediate outcomes and may be appropriate for tasks requiring rapid responses or short operational horizons.

Industrial autonomous mobile robots provide representative examples of MDP-based decision-making. A robot operating within a warehouse must continuously evaluate navigation routes, transportation priorities, congestion conditions, charging requirements, and mission deadlines. An MDP can represent these decisions within a unified framework, allowing the robot to optimize expected operational performance across multiple sequential actions.

Fleet management systems extend MDP applications from individual robots to coordinated groups of autonomous machines. The system state may include robot locations, mission assignments, battery levels, resource availability, and traffic conditions. Actions may involve task allocation, route adjustment, charging schedules, or resource redistribution. The resulting decision-making problem becomes increasingly complex as fleet size and operational interactions expand.

Predictive maintenance represents another practical application of MDP modeling. Equipment states can describe operating conditions, degradation levels, accumulated usage, and estimated failure probabilities. Available actions may include continuing operation, scheduling inspections, replacing components, or performing preventive maintenance. The objective is to balance maintenance costs, equipment availability, operational reliability, and long-term productivity.

Many practical systems cannot satisfy the Markov property using directly available observations alone. Sensor limitations, communication delays, hidden mechanical conditions, and unobserved environmental variables may prevent complete state identification. Partially Observable Markov Decision Processes address this limitation by representing uncertainty about underlying states through belief distributions updated using observations and transition models.

Accurate transition models are often difficult to construct for complex physical environments. Model-based approaches can use engineering simulations, digital twins, and operational data to approximate system dynamics, while model-free reinforcement learning can estimate values directly from observed interactions. However, uncontrolled exploration in physical environments may introduce unacceptable risks, making simulation and controlled validation particularly important.

Practical MDP implementations require systematic validation before operational deployment. Engineers should evaluate state representation adequacy, transition model accuracy, reward consistency, policy stability, and compliance with safety constraints. Testing under representative environmental conditions, unexpected disturbances, and degraded operating modes helps identify weaknesses that may not appear during simplified simulation experiments.

Ultimately, applying Markov Decision Processes to real systems requires balancing mathematical tractability with operational realism. Effective models preserve essential decision-making information while avoiding unnecessary complexity and explicitly accounting for uncertainty, physical limitations, and safety requirements. These considerations establish the foundation for applying Dynamic Programming and subsequent reinforcement learning algorithms to practical engineering systems.

마르코프 결정 과정(Markov Decision Process, MDP)은 실제 시스템(Real-World System)에서 발생하는 순차적 의사결정 문제(Sequential Decision-Making Problem)를 표현하기 위한 체계적인 수학적 프레임워크(Mathematical Framework)를 제공한다. 단순화된 실험 환경과 달리 실제 응용 분야에서는 복잡한 운영 조건(Operational Condition), 불확실한 환경 동역학(Environmental Dynamics), 불완전한 관측(Incomplete Observation), 여러 상충하는 목표(Competing Objective)가 존재한다. MDP 프레임워크는 이러한 문제를 상태(State), 행동(Action), 상태 전이 확률(Transition Probability), 보상(Reward), 장기적 성능 목표(Long-Term Performance Objective)로 구조화한다.

실제 시스템에 MDP를 적용하는 과정은 의사결정 문제를 식별하고 적절한 시스템 경계(System Boundary)를 설정하는 것에서 시작된다. 엔지니어는 어떤 환경 변수(Environmental Variable)가 운영 결과에 영향을 미치는지, 어떤 의사결정을 제어할 수 있는지, 어떤 외부 요인(External Factor)이 불확실성(Uncertainty)을 발생시키는지를 결정해야 한다. 잘 정의된 MDP는 효과적인 순차적 의사결정에 필요한 정보를 유지하면서 제어 가능한 행동(Controllable Action)과 환경 동역학을 구분한다.

상태 표현(State Representation)은 실용적인 MDP 모델을 구축할 때 가장 중요하게 고려해야 하는 요소 중 하나이다. 자율이동로봇(Autonomous Mobile Robot, AMR)에서 상태는 위치(Position), 방향(Orientation), 속도(Velocity), 배터리 용량(Battery Capacity), 적재 상태(Payload Status), 장애물 근접도(Obstacle Proximity), 임무 진행 상황(Mission Progress)을 포함할 수 있다. 선택된 변수는 이전 관측과 행동의 전체 이력을 요구하지 않으면서 이후의 시스템 행동(System Behavior)을 예측하는 데 충분한 정보를 제공해야 한다.

실제 시스템에는 작은 이산 테이블(Discrete Table)로 직접 표현하기 어려운 연속 상태 변수(Continuous State Variable)가 빈번하게 존재한다. 상태 이산화(State Discretization)는 연속적인 측정값을 유한한 구간(Finite Interval) 또는 운영 범주(Operational Category)로 분할하는 실용적인 접근 방법을 제공한다. 예를 들어 배터리 용량은 여러 충전 수준(Charge Level)으로 분류할 수 있으며, 로봇의 속도는 정지 상태(Stationary), 저속(Low-Speed), 정상 속도(Normal-Speed)의 운영 조건으로 구분할 수 있다.

행동 표현(Action Representation)은 물리적 시스템(Physical System)의 실제 기능과 운영 제약조건(Operational Constraint)을 반영해야 한다. 자율주행 로봇(Autonomous Robot)은 전진(Moving Forward), 방향 변경(Changing Direction), 감속(Reducing Velocity), 정지(Stopping), 충전 스테이션 복귀(Returning to a Charging Station), 작업자 지원 요청(Requesting Human Assistance)과 같은 행동을 선택할 수 있다. 각각의 행동에는 명확하게 정의된 실행 조건(Execution Condition)과 기대 결과(Expected Consequence)가 있어야 하며, 이를 통해 수학적 의사결정과 물리적 운영 사이의 일관성(Consistency)을 보장할 수 있다.

상태 전이 확률(Transition Probability)은 특정 행동이 실행된 이후 실제 시스템이 어떻게 변화하는지를 설명한다. 결정론적 격자 세계 환경(Deterministic Gridworld Environment)과 달리 물리적 시스템은 센서 잡음(Sensor Noise), 기계적 변동(Mechanical Variation), 환경 교란(Environmental Disturbance), 예측하기 어려운 인간 활동(Unpredictable Human Activity)으로 인해 확률적 행동(Stochastic Behavior)을 빈번하게 나타낸다. 상태 전이 모델(Transition Model)은 과거 운영 기록(Historical Operational Record), 통제된 실험(Controlled Experiment), 시뮬레이션 환경(Simulation Environment), 엔지니어링 지식(Engineering Knowledge)을 통해 추정할 수 있다.

보상 공학(Reward Engineering)은 운영 목표(Operational Objective)를 순차적 의사결정을 유도하는 수치적 피드백(Numerical Feedback)으로 변환한다. 산업용 로봇(Industrial Robotics) 분야에서 양의 보상(Positive Reward)은 성공적인 임무 완료(Successful Mission Completion), 효율적인 운송(Efficient Transportation), 정확한 위치 결정(Accurate Positioning)을 나타낼 수 있다. 반면 음의 보상(Negative Reward)은 과도한 에너지 소비(Excessive Energy Consumption), 운영 지연(Operational Delay), 주행 실패(Unsuccessful Navigation)를 나타낼 수 있다. 보상 함수(Reward Function)는 바람직하지 않은 행동을 유도하지 않으면서 상충하는 목표 사이의 균형을 유지해야 한다.

안전 요구사항(Safety Requirement)은 보상 페널티(Reward Penalty)만으로 항상 해결할 수 없는 추가적인 고려사항을 발생시킨다. 물리적 시스템은 운영 경계(Operational Boundary), 충돌 회피 요구사항(Collision Avoidance Requirement), 장비 한계(Equipment Limitation), 비상 절차(Emergency Procedure)를 준수해야 한다. 제약 마르코프 결정 과정(Constrained Markov Decision Process, CMDP)은 명시적 제약조건(Explicit Constraint)을 통합하여 기존의 MDP 정식화(Formulation)를 확장하며, 독립적인 안전 메커니즘(Independent Safety Mechanism)은 실행 과정에서 허용할 수 없는 행동(Unacceptable Action)을 방지할 수 있다.

할인율(Discount Factor)은 실제 시스템이 즉각적인 운영 이익(Immediate Operational Benefit)과 미래 결과(Future Consequence) 사이의 균형을 어떻게 유지할 것인지를 결정한다. 상대적으로 높은 할인율은 충분한 배터리 용량을 유지하거나 불필요한 기계적 응력(Mechanical Stress)을 감소시키는 것과 같이 장기적 성능(Long-Term Performance)을 보존하는 의사결정을 유도한다. 낮은 할인율은 즉각적인 결과(Immediate Outcome)를 강조하며, 신속한 대응(Rapid Response)이나 짧은 운영 시간 범위(Short Operational Horizon)를 요구하는 과제에 적합할 수 있다.

산업용 자율이동로봇(Industrial Autonomous Mobile Robot)은 MDP 기반 의사결정(MDP-Based Decision-Making)의 대표적인 적용 사례를 제공한다. 물류창고(Warehouse) 내부에서 운영되는 로봇은 주행 경로(Navigation Route), 운송 우선순위(Transportation Priority), 혼잡 상태(Congestion Condition), 충전 요구사항(Charging Requirement), 임무 완료 기한(Mission Deadline)을 지속적으로 평가해야 한다. MDP는 이러한 의사결정을 통합된 프레임워크(Unified Framework) 내부에서 표현할 수 있으며, 로봇이 여러 순차적 행동에 걸쳐 기대 운영 성능(Expected Operational Performance)을 최적화할 수 있도록 한다.

군집 관리 시스템(Fleet Management System)은 MDP의 적용 범위를 개별 로봇(Individual Robot)에서 협조적으로 운영되는 자율 기계 집단(Coordinated Group of Autonomous Machines)으로 확장한다. 시스템 상태(System State)는 로봇 위치(Robot Location), 임무 할당 상태(Mission Assignment), 배터리 수준(Battery Level), 자원 가용성(Resource Availability), 교통 상태(Traffic Condition)를 포함할 수 있다. 행동은 작업 할당(Task Allocation), 경로 조정(Route Adjustment), 충전 일정 관리(Charging Schedule), 자원 재분배(Resource Redistribution)를 포함할 수 있다. 결과적으로 군집 규모(Fleet Size)와 운영 상호작용(Operational Interaction)이 확대될수록 의사결정 문제는 더욱 복잡해진다.

예지 정비(Predictive Maintenance)는 MDP 모델링의 또 다른 실용적인 적용 사례이다. 장비 상태(Equipment State)는 운영 조건(Operating Condition), 열화 수준(Degradation Level), 누적 사용량(Accumulated Usage), 추정 고장 확률(Estimated Failure Probability)을 설명할 수 있다. 선택 가능한 행동에는 운영 지속(Continuing Operation), 검사 일정 수립(Scheduling Inspection), 부품 교체(Component Replacement), 예방 정비(Preventive Maintenance) 수행 등이 포함될 수 있다. 이러한 시스템의 목표는 정비 비용(Maintenance Cost), 장비 가용성(Equipment Availability), 운영 신뢰성(Operational Reliability), 장기적 생산성(Long-Term Productivity) 사이의 균형을 유지하는 것이다.

많은 실제 시스템은 직접적으로 획득할 수 있는 관측 정보만으로 마르코프 속성(Markov Property)을 충족할 수 없다. 센서 한계(Sensor Limitation), 통신 지연(Communication Delay), 숨겨진 기계적 상태(Hidden Mechanical Condition), 관측되지 않은 환경 변수(Unobserved Environmental Variable)는 완전한 상태 식별(Complete State Identification)을 어렵게 만들 수 있다. 부분 관측 마르코프 결정 과정(Partially Observable Markov Decision Process, POMDP)은 관측 정보와 상태 전이 모델을 사용하여 갱신되는 신념 분포(Belief Distribution)를 통해 실제 내부 상태에 대한 불확실성을 표현함으로써 이러한 한계를 해결한다.

복잡한 물리적 환경에서는 정확한 상태 전이 모델(Accurate Transition Model)을 구축하기 어려운 경우가 많다. 모델 기반 접근 방법(Model-Based Approach)은 엔지니어링 시뮬레이션(Engineering Simulation), 디지털 트윈(Digital Twin), 운영 데이터(Operational Data)를 사용하여 시스템 동역학(System Dynamics)을 근사할 수 있다. 반면 모델 프리 강화학습(Model-Free Reinforcement Learning)은 관측된 상호작용(Observed Interaction)으로부터 가치를 직접 추정할 수 있다. 그러나 물리적 환경에서 통제되지 않은 탐색(Uncontrolled Exploration)은 허용할 수 없는 위험을 발생시킬 수 있으므로 시뮬레이션과 통제된 검증(Controlled Validation)이 특히 중요하다.

실용적인 MDP 구현(Practical MDP Implementation)은 실제 운영 환경에 배포(Operational Deployment)하기 전에 체계적인 검증(Systematic Validation)을 요구한다. 엔지니어는 상태 표현의 적절성(State Representation Adequacy), 상태 전이 모델의 정확성(Transition Model Accuracy), 보상 일관성(Reward Consistency), 정책 안정성(Policy Stability), 안전 제약조건 준수 여부(Safety Constraint Compliance)를 평가해야 한다. 대표적인 환경 조건(Representative Environmental Condition), 예상하지 못한 교란(Unexpected Disturbance), 성능 저하 운영 모드(Degraded Operating Mode)에서의 시험은 단순화된 시뮬레이션 실험에서 나타나지 않을 수 있는 취약점(Weakness)을 식별하는 데 도움을 준다.

궁극적으로 실제 시스템에 마르코프 결정 과정을 적용하려면 수학적 해결 가능성(Mathematical Tractability)과 운영 현실성(Operational Realism) 사이의 균형을 유지해야 한다. 효과적인 모델은 불필요한 복잡성(Unnecessary Complexity)을 회피하면서 핵심적인 의사결정 정보(Essential Decision-Making Information)를 보존하고, 불확실성(Uncertainty), 물리적 한계(Physical Limitation), 안전 요구사항(Safety Requirement)을 명시적으로 고려한다. 이러한 고려사항은 동적 계획법(Dynamic Programming)과 이후의 강화학습 알고리즘(Reinforcement Learning Algorithm)을 실제 엔지니어링 시스템(Practical Engineering System)에 적용하기 위한 기반을 확립한다.
