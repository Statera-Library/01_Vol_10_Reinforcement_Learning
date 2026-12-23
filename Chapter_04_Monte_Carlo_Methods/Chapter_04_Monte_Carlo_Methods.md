**Volume 10. Reinforcement Learning**


# 04. Monte Carlo Methods

## 04.00 Learning from Sampled Episodes

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

Monte Carlo (MC) methods introduce a fundamental approach to reinforcement learning in which an agent learns directly from sampled experience rather than relying on a complete mathematical model of the environment. Unlike Dynamic Programming (DP), which requires knowledge of state transition probabilities and reward distributions, Monte Carlo methods estimate value functions by observing the outcomes of actual or simulated interactions.

An episode represents a complete sequence of interactions between an agent and its environment, beginning with an initial state and ending when a terminal condition is reached. During each episode, the agent selects actions according to a policy, receives rewards, and transitions between states. The resulting sequence of states, actions, and rewards provides the empirical information required for learning.

A sampled episode represents one possible realization of the underlying Markov Decision Process (MDP). Even when an agent begins from the same initial state and follows the same policy, different episodes may produce different outcomes because of environmental uncertainty or stochastic action selection. Monte Carlo learning addresses this variability by collecting multiple episodes and aggregating their observed returns.

The return is the cumulative discounted reward obtained from a particular time step until the termination of an episode. A discount factor, commonly represented by gamma, determines the relative importance of immediate and future rewards. A discount factor close to one emphasizes long-term consequences, while a smaller value places greater importance on rewards received shortly after an action.

The central principle of Monte Carlo learning is that the expected return associated with a state or state-action pair can be approximated by averaging sampled returns. As the number of representative observations increases, the empirical average approaches the corresponding expected value under appropriate statistical conditions. This principle establishes a direct relationship between probability theory and reinforcement learning.

Monte Carlo methods are classified as model-free learning approaches because they do not require explicit access to environmental transition probabilities. The agent only needs the ability to interact with the environment or obtain suitable recorded trajectories. This characteristic makes Monte Carlo learning particularly useful when environmental dynamics are unknown, complex, or difficult to express mathematically.

A significant distinction between Monte Carlo methods and Dynamic Programming concerns the construction of learning targets. Dynamic Programming calculates expected values across possible successor states using an environmental model. Monte Carlo methods instead use realized returns from sampled trajectories. Consequently, they replace exhaustive expectation calculations with statistical estimation based on experience.

Classical episodic Monte Carlo learning also differs from Temporal Difference (TD) learning because it does not bootstrap its estimates from existing value functions. Instead, the learning target is calculated from the rewards observed through episode termination. This eliminates dependence on estimated successor-state values but generally introduces greater variability into the learning targets.

During experience collection, the agent typically records each visited state, selected action, and received reward in an episode buffer. After termination, the accumulated rewards can be processed backward to calculate the discounted return associated with each time step. These returns are subsequently used to update the corresponding entries in a state-value table or an action-value table.

When a particular state appears multiple times within an episode, different strategies can determine which observations contribute to value estimation. First-visit Monte Carlo methods use the return following the first occurrence of a state, whereas every-visit Monte Carlo methods incorporate returns following all occurrences. Both approaches can produce consistent estimates under suitable sampling and convergence conditions.

The effectiveness of episode-based learning depends strongly on exploration. If an agent repeatedly selects the same actions, certain states and state-action pairs may remain unobserved. Their values cannot be reliably estimated from missing experience. Exploration strategies such as epsilon-greedy action selection help expand experience coverage while allowing the agent to exploit its current knowledge.

Monte Carlo prediction focuses on estimating the value functions associated with a given policy, whereas Monte Carlo control combines value estimation with policy improvement. By repeatedly evaluating observed returns and adjusting action preferences, an agent can progressively discover more effective behavior. These two objectives establish the foundation for subsequent prediction and control algorithms.

Experience generation and policy evaluation do not necessarily need to use the same policy. On-policy Monte Carlo methods evaluate or improve the policy responsible for generating experience, while off-policy methods estimate the value of a different target policy. Off-policy learning generally requires appropriate coverage and statistical corrections, such as importance sampling, to account for policy differences.

Although Monte Carlo methods avoid model-based computation and bootstrapping, their reliance on complete sampled returns can produce substantial variance. Long episodes, stochastic transitions, and delayed rewards increase uncertainty in individual observations. Furthermore, conventional episodic Monte Carlo updates must wait until the relevant trajectory is completed, limiting their responsiveness during extended interactions.

Sample efficiency describes how effectively an algorithm converts environmental interactions into useful knowledge. Monte Carlo methods may require many episodes before value estimates become sufficiently reliable, particularly when successful outcomes are rare. Incremental averaging, appropriate exploration, controlled experimental conditions, and parallel episode generation can improve practical learning efficiency.

The FrozenLake environment provides a useful experimental foundation for understanding sampled episodes. An agent navigates a discrete grid containing safe locations, hazardous holes, and a goal. Even with deterministic transitions, exploratory action selection can generate different trajectories. Repeated episodes allow the agent to estimate the long-term consequences of visiting particular states and selecting particular actions.

For experimental validation, Monte Carlo estimates can be compared with reference value functions obtained through Dynamic Programming under matching policies, discount factors, and termination conditions. Such comparisons help quantify estimation error, convergence behavior, and sampling requirements. Reproducible random seeds and consistent environment configurations further support reliable algorithm evaluation.

Learning from sampled episodes establishes the conceptual bridge between exact model-based planning and experience-driven reinforcement learning. It introduces empirical return estimation, exploration, statistical uncertainty, and policy-dependent experience collection without requiring neural networks. These foundations prepare the agent for Monte Carlo prediction, Monte Carlo control, and subsequent Temporal Difference learning.

몬테카를로 방법(Monte Carlo Methods, MC)은 환경(Environment)의 완전한 수학적 모델에 의존하지 않고, 에이전트(Agent)가 표본화된 경험(Sampled Experience)으로부터 직접 학습하는 강화학습(Reinforcement Learning)의 기본적인 접근법이다. 상태 전이 확률(State Transition Probability)과 보상 분포(Reward Distribution)에 대한 지식이 필요한 동적 계획법(Dynamic Programming, DP)과 달리, 몬테카를로 방법은 실제 또는 시뮬레이션 상호작용의 결과를 관찰하여 가치 함수(Value Function)를 추정한다.

에피소드(Episode)는 초기 상태(Initial State)에서 시작하여 종료 조건(Terminal Condition)에 도달할 때까지 에이전트와 환경 사이에서 발생하는 완전한 상호작용 시퀀스(Interaction Sequence)를 의미한다. 각 에피소드에서 에이전트는 정책(Policy)에 따라 행동(Action)을 선택하고, 보상(Reward)을 받으며, 상태(State) 사이를 이동한다. 이렇게 생성된 상태, 행동 및 보상의 시퀀스는 학습에 필요한 경험적 정보(Empirical Information)를 제공한다.

표본화된 에피소드(Sampled Episode)는 기반이 되는 마르코프 결정 과정(Markov Decision Process, MDP)에서 발생할 수 있는 하나의 실현 결과(Realization)를 나타낸다. 에이전트가 동일한 초기 상태에서 시작하고 동일한 정책을 따르더라도 환경의 불확실성(Environmental Uncertainty)이나 확률적 행동 선택(Stochastic Action Selection)으로 인해 서로 다른 결과가 발생할 수 있다. 몬테카를로 학습은 여러 에피소드를 수집하고 관측된 반환값(Return)을 집계하여 이러한 변동성(Variability)을 처리한다.

반환값(Return)은 특정 시점(Time Step)부터 에피소드가 종료될 때까지 획득한 누적 할인 보상(Cumulative Discounted Reward)을 의미한다. 일반적으로 감마(Gamma)로 표현되는 할인 계수(Discount Factor)는 즉각적인 보상(Immediate Reward)과 미래 보상(Future Reward)의 상대적인 중요도를 결정한다. 할인 계수가 1에 가까울수록 장기적인 결과를 중요하게 고려하며, 값이 작을수록 행동 직후에 획득하는 보상에 더 높은 중요도를 부여한다.

몬테카를로 학습(Monte Carlo Learning)의 핵심 원리는 특정 상태 또는 상태-행동 쌍(State-Action Pair)에 대한 기대 반환값(Expected Return)을 표본화된 반환값의 평균으로 근사할 수 있다는 것이다. 대표성을 갖는 관측값의 수가 증가하면 적절한 통계적 조건에서 경험적 평균(Empirical Average)은 해당 기댓값(Expected Value)에 접근한다. 이러한 원리는 확률 이론(Probability Theory)과 강화학습 사이의 직접적인 관계를 확립한다.

몬테카를로 방법은 환경의 상태 전이 확률에 명시적으로 접근할 필요가 없기 때문에 모델 프리 학습(Model-Free Learning) 접근법으로 분류된다. 에이전트는 환경과 상호작용하거나 적절하게 기록된 궤적(Trajectory)을 획득할 수 있는 능력만 필요하다. 이러한 특성으로 인해 몬테카를로 학습은 환경 동역학(Environment Dynamics)이 알려지지 않았거나 복잡하고 수학적으로 표현하기 어려운 상황에서 특히 유용하다.

몬테카를로 방법과 동적 계획법의 중요한 차이점은 학습 목표값(Learning Target)을 구성하는 방식에 있다. 동적 계획법은 환경 모델(Environment Model)을 사용하여 발생 가능한 후속 상태(Successor State)들의 기댓값을 계산한다. 반면, 몬테카를로 방법은 표본화된 궤적(Sampled Trajectory)에서 실제로 관측된 반환값을 사용한다. 따라서 모든 가능성을 고려하는 기댓값 계산을 경험 기반의 통계적 추정(Statistical Estimation)으로 대체한다.

고전적인 에피소드 기반 몬테카를로 학습(Classical Episodic Monte Carlo Learning)은 기존 가치 함수로부터 추정값을 갱신하는 부트스트래핑(Bootstrapping)을 사용하지 않는다는 점에서 시간차 학습(Temporal Difference Learning, TD)과도 차이가 있다. 대신 에피소드가 종료될 때까지 관측된 보상을 기반으로 학습 목표값을 계산한다. 이는 추정된 후속 상태 가치에 대한 의존성을 제거하지만, 일반적으로 학습 목표값의 변동성을 증가시킨다.

경험 수집(Experience Collection) 과정에서 에이전트는 일반적으로 방문한 각 상태, 선택한 행동 및 획득한 보상을 에피소드 버퍼(Episode Buffer)에 기록한다. 에피소드가 종료되면 누적된 보상을 역방향으로 처리하여 각 시점에 해당하는 할인 반환값(Discounted Return)을 계산할 수 있다. 이후 이러한 반환값을 사용하여 상태 가치 테이블(State-Value Table) 또는 행동 가치 테이블(Action-Value Table)의 해당 항목을 갱신한다.

특정 상태가 하나의 에피소드 내에서 여러 번 등장하는 경우, 어떤 관측값을 가치 추정(Value Estimation)에 반영할 것인지 결정하기 위해 서로 다른 전략을 사용할 수 있다. 최초 방문 몬테카를로 방법(First-Visit Monte Carlo Methods)은 해당 상태가 처음 등장한 이후의 반환값을 사용하며, 모든 방문 몬테카를로 방법(Every-Visit Monte Carlo Methods)은 모든 방문 이후의 반환값을 반영한다. 두 접근법 모두 적절한 표본화 및 수렴 조건(Convergence Condition)에서 일치성 있는 추정값(Consistent Estimate)을 생성할 수 있다.

에피소드 기반 학습(Episode-Based Learning)의 효과는 탐험(Exploration)에 크게 의존한다. 에이전트가 동일한 행동만 반복적으로 선택하면 특정 상태와 상태-행동 쌍이 관측되지 않을 수 있다. 경험이 존재하지 않는 대상의 가치는 신뢰성 있게 추정할 수 없다. 엡실론 탐욕적 행동 선택(Epsilon-Greedy Action Selection)과 같은 탐험 전략(Exploration Strategy)은 에이전트가 현재 지식을 활용하면서 경험의 포괄 범위(Experience Coverage)를 확장하도록 지원한다.

몬테카를로 예측(Monte Carlo Prediction)은 주어진 정책에 대한 가치 함수를 추정하는 데 중점을 두는 반면, 몬테카를로 제어(Monte Carlo Control)는 가치 추정과 정책 개선(Policy Improvement)을 결합한다. 에이전트는 관측된 반환값을 반복적으로 평가하고 행동 선호도(Action Preference)를 조정함으로써 점진적으로 더욱 효과적인 행동 방식을 발견할 수 있다. 이러한 두 가지 목적은 이후에 다루게 될 예측 알고리즘(Prediction Algorithm)과 제어 알고리즘(Control Algorithm)의 기반을 형성한다.

경험 생성(Experience Generation)과 정책 평가(Policy Evaluation)에 반드시 동일한 정책을 사용할 필요는 없다. 온 정책 몬테카를로 방법(On-Policy Monte Carlo Methods)은 경험을 생성하는 정책 자체를 평가하거나 개선하는 반면, 오프 정책 몬테카를로 방법(Off-Policy Monte Carlo Methods)은 서로 다른 목표 정책(Target Policy)의 가치를 추정한다. 오프 정책 학습(Off-Policy Learning)은 일반적으로 정책 간 차이를 반영하기 위해 적절한 경험 포괄 범위와 중요도 표본추출(Importance Sampling)과 같은 통계적 보정(Statistical Correction)을 필요로 한다.

몬테카를로 방법은 모델 기반 계산(Model-Based Computation)과 부트스트래핑을 사용하지 않지만, 완전한 표본 반환값(Sampled Return)에 의존하기 때문에 상당한 분산(Variance)이 발생할 수 있다. 긴 에피소드, 확률적 상태 전이(Stochastic State Transition), 지연 보상(Delayed Reward)은 개별 관측값의 불확실성을 증가시킨다. 또한 전통적인 에피소드 기반 몬테카를로 갱신은 관련 궤적이 완료될 때까지 기다려야 하므로 장시간 상호작용 과정에서 학습의 응답성(Responsiveness)이 제한된다.

표본 효율성(Sample Efficiency)은 알고리즘이 환경과의 상호작용을 얼마나 효과적으로 유용한 지식으로 변환하는지를 나타낸다. 몬테카를로 방법은 가치 추정값이 충분한 신뢰성을 확보하기까지 많은 에피소드를 필요로 할 수 있으며, 특히 성공적인 결과가 드물게 발생하는 환경에서는 이러한 문제가 더욱 두드러진다. 점진적 평균 계산(Incremental Averaging), 적절한 탐험, 통제된 실험 조건(Controlled Experimental Condition), 병렬 에피소드 생성(Parallel Episode Generation)은 실질적인 학습 효율성(Learning Efficiency)을 향상할 수 있다.

프로즌레이크 환경(FrozenLake Environment)은 표본화된 에피소드를 이해하기 위한 유용한 실험적 기반을 제공한다. 에이전트는 안전한 위치, 위험한 구멍 및 목표 지점으로 구성된 이산 격자(Discrete Grid) 환경에서 이동한다. 결정론적 상태 전이(Deterministic State Transition)를 사용하는 경우에도 탐험적 행동 선택(Exploratory Action Selection)을 통해 서로 다른 궤적을 생성할 수 있다. 반복적인 에피소드를 통해 에이전트는 특정 상태를 방문하고 특정 행동을 선택하는 것이 장기적으로 어떠한 결과를 가져오는지 추정할 수 있다.

실험적 검증(Experimental Validation)을 위해 동일한 정책, 할인 계수 및 종료 조건에서 동적 계획법으로 획득한 기준 가치 함수(Reference Value Function)와 몬테카를로 추정값(Monte Carlo Estimate)을 비교할 수 있다. 이러한 비교는 추정 오차(Estimation Error), 수렴 특성(Convergence Behavior), 표본화 요구사항(Sampling Requirement)을 정량적으로 분석하는 데 도움이 된다. 재현 가능한 난수 시드(Random Seed)와 일관된 환경 구성(Environment Configuration)은 신뢰성 있는 알고리즘 평가(Algorithm Evaluation)를 추가적으로 지원한다.

표본화된 에피소드로부터의 학습(Learning from Sampled Episodes)은 정확한 모델 기반 계획(Exact Model-Based Planning)과 경험 기반 강화학습(Experience-Driven Reinforcement Learning)을 연결하는 개념적 가교 역할을 수행한다. 신경망(Neural Network)을 사용하지 않고도 경험적 반환값 추정(Empirical Return Estimation), 탐험, 통계적 불확실성(Statistical Uncertainty), 정책 의존적 경험 수집(Policy-Dependent Experience Collection)의 개념을 도입한다. 이러한 기반은 몬테카를로 예측, 몬테카를로 제어 및 이후의 시간차 학습을 이해하고 구현하기 위한 핵심적인 토대를 제공한다.

## 04.01 Monte Carlo Prediction [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

Monte Carlo Prediction is a model-free reinforcement learning method that estimates the value function of a given policy by averaging returns obtained from sampled episodes. Unlike Dynamic Programming, which calculates expected returns using known transition probabilities and reward distributions, Monte Carlo Prediction relies entirely on observed experience. Its primary objective is policy evaluation rather than policy optimization.

The state-value function represents the expected cumulative discounted reward that an agent receives when starting from a particular state and subsequently following a specified policy. Monte Carlo Prediction approximates this expectation by collecting multiple episodes and calculating the returns associated with visits to that state. The resulting estimates reflect the long-term consequences of following the evaluated policy.

An episode begins when the environment is initialized and continues until a terminal state or a defined episodic termination condition is reached. At each time step, the agent observes the current state, selects an action according to its policy, and receives a reward. The complete trajectory contains the information required to calculate the actual return associated with each visited state and state-action pair.

The discounted return is calculated by accumulating future rewards from a particular time step until episode termination. Each reward is weighted according to its temporal distance using the discount factor gamma. A discount factor of one treats all subsequent rewards equally in a finite episode, while smaller values progressively reduce the contribution of distant rewards. This determines the effective planning horizon.

First-visit Monte Carlo Prediction estimates the value of a state using only the return associated with its first occurrence within each episode. If the same state appears repeatedly, subsequent occurrences are excluded from that episode\'s update for the state. Across multiple independently generated episodes, the collected first-visit returns provide observations from which the expected state value can be estimated.

Every-visit Monte Carlo Prediction incorporates the returns associated with every occurrence of a state within an episode. When a state is visited several times, each occurrence contributes a separate return to the value estimate. Although observations within the same episode may be statistically correlated, every-visit estimation can converge to the correct policy value under appropriate visitation and sampling conditions.

Both first-visit and every-visit approaches rely on the statistical principle that empirical averages approach expected values as sufficient representative observations are collected. Their finite-sample behavior may differ because they use different numbers and distributions of observations. Neither approach is universally superior, and their relative performance depends on episode structure, state visitation frequency, and return variability.

A straightforward implementation maintains a state-value table, a cumulative return table, and a visitation count table. After each episode, the algorithm calculates the relevant returns and updates the accumulated statistics for visited states. Dividing the cumulative return by the corresponding visitation count produces the estimated state value. Unvisited states retain their initial estimates until suitable experience becomes available.

Incremental averaging provides a more memory-efficient alternative to storing all historical returns. Each value estimate is updated by adding the difference between the newly observed return and the current estimate, multiplied by the reciprocal of the visitation count. This produces the same arithmetic average without retaining individual historical observations, making tabular Monte Carlo Prediction computationally practical.

A constant learning rate can also be used instead of the reciprocal visitation count. This assigns greater relative importance to recent observations and allows estimates to respond to changing environmental conditions or policies. However, a constant learning rate generally produces persistent fluctuations in stationary stochastic environments. Sample averaging is therefore a natural baseline for evaluating a fixed policy.

Monte Carlo Prediction can estimate action-value functions in addition to state-value functions. An action-value function represents the expected return obtained by taking a particular action in a given state and subsequently following the evaluated policy. Estimating these values requires sufficient observations of individual state-action pairs. This extension provides the foundation for Monte Carlo Control without requiring an explicit environment model.

The accuracy of Monte Carlo Prediction depends strongly on experience coverage. A deterministic policy may prevent certain actions or states from being observed, leaving their corresponding values unknown. A stochastic policy can increase coverage by assigning nonzero probabilities to alternative actions. Nevertheless, the resulting value estimates describe the policy actually being evaluated rather than an unrelated optimal policy.

Unlike Temporal Difference learning, Monte Carlo Prediction does not bootstrap from existing estimates of successor-state values. Its learning targets consist of complete observed returns, which avoids errors caused directly by inaccurate bootstrap targets. However, environmental randomness, stochastic action selection, and delayed rewards can introduce substantial variance, especially when episodes contain many transitions.

The FrozenLake benchmark provides a practical environment for implementing Monte Carlo Prediction through the D03 algorithm in the WG-RL-01 repository. Deterministic 4x4 and 8x8 configurations support controlled tabular experiments, while stochastic policies generate diverse trajectories. A fixed evaluation policy, consistent discount factor, and explicit termination handling establish a reproducible experimental foundation.

During implementation, the agent generates an episode and processes its rewards backward to calculate discounted returns efficiently. First-visit updates must identify the earliest chronological occurrence of each state rather than its first occurrence during backward processing. Genuine termination must also be distinguished from time-limit truncation, since an incomplete trajectory does not necessarily provide the full Monte Carlo return.

Experimental evaluation can compare the estimated state-value function with a reference obtained through Dynamic Programming for the same policy. Mean absolute error, root mean squared error, visitation counts, and convergence curves provide useful quantitative measurements. Multiple random seeds help distinguish systematic algorithmic behavior from sampling variability, while comparisons between first-visit and every-visit estimation reveal practical trade-offs.

Monte Carlo Prediction establishes a direct connection between statistical estimation and reinforcement learning by transforming complete sampled episodes into meaningful value estimates. Its simplicity, model independence, and absence of bootstrapping make it an important classical learning algorithm. Understanding its implementation and limitations prepares learners for Monte Carlo Control, off-policy evaluation, and Temporal Difference Prediction.

몬테카를로 예측(Monte Carlo Prediction)은 표본화된 에피소드(Sampled Episode)에서 획득한 반환값(Return)의 평균을 계산하여 주어진 정책(Policy)의 가치 함수(Value Function)를 추정하는 모델 프리 강화학습(Model-Free Reinforcement Learning) 방법이다. 알려진 상태 전이 확률(State Transition Probability)과 보상 분포(Reward Distribution)를 사용하여 기대 반환값(Expected Return)을 계산하는 동적 계획법(Dynamic Programming)과 달리, 몬테카를로 예측은 전적으로 관측된 경험(Observed Experience)에 의존한다. 주요 목적은 정책 최적화(Policy Optimization)가 아닌 정책 평가(Policy Evaluation)이다.

상태 가치 함수(State-Value Function)는 에이전트(Agent)가 특정 상태에서 시작하여 지정된 정책을 따를 때 획득할 것으로 기대되는 누적 할인 보상(Cumulative Discounted Reward)을 나타낸다. 몬테카를로 예측은 여러 에피소드를 수집하고 해당 상태를 방문했을 때의 반환값을 계산함으로써 이러한 기댓값(Expected Value)을 근사한다. 이렇게 생성된 추정값은 평가 대상 정책을 따르는 것이 장기적으로 어떠한 결과를 가져오는지 반영한다.

에피소드(Episode)는 환경(Environment)이 초기화될 때 시작되며, 종료 상태(Terminal State) 또는 정의된 에피소드 종료 조건(Episodic Termination Condition)에 도달할 때까지 지속된다. 각 시점(Time Step)에서 에이전트는 현재 상태를 관측하고, 정책에 따라 행동(Action)을 선택하며, 보상(Reward)을 획득한다. 완전한 궤적(Complete Trajectory)은 방문한 각 상태와 상태-행동 쌍(State-Action Pair)에 해당하는 실제 반환값을 계산하는 데 필요한 정보를 포함한다.

할인 반환값(Discounted Return)은 특정 시점부터 에피소드가 종료될 때까지 미래 보상(Future Reward)을 누적하여 계산한다. 각 보상에는 할인 계수(Discount Factor)인 감마(Gamma)를 사용하여 시간적 거리(Temporal Distance)에 따른 가중치를 부여한다. 할인 계수가 1이면 유한한 에피소드에서 모든 후속 보상을 동일하게 취급하며, 값이 작을수록 시간적으로 먼 보상의 기여도가 점진적으로 감소한다. 이는 유효 계획 범위(Effective Planning Horizon)를 결정한다.

최초 방문 몬테카를로 예측(First-Visit Monte Carlo Prediction)은 각 에피소드 내에서 특정 상태가 처음 등장했을 때의 반환값만 사용하여 해당 상태의 가치를 추정한다. 동일한 상태가 반복적으로 등장하더라도 이후 방문은 해당 에피소드의 상태 가치 갱신(State-Value Update)에서 제외된다. 독립적으로 생성된 여러 에피소드에서 수집한 최초 방문 반환값(First-Visit Return)은 기대 상태 가치(Expected State Value)를 추정하기 위한 관측값을 제공한다.

모든 방문 몬테카를로 예측(Every-Visit Monte Carlo Prediction)은 하나의 에피소드 내에서 특정 상태가 등장하는 모든 경우에 해당하는 반환값을 반영한다. 동일한 상태를 여러 번 방문하면 각 방문에서 획득한 반환값이 개별적으로 가치 추정(Value Estimation)에 기여한다. 동일한 에피소드 내의 관측값은 통계적으로 상관관계(Statistical Correlation)를 가질 수 있지만, 적절한 방문 및 표본화 조건(Sampling Condition)에서는 모든 방문 추정 방식도 올바른 정책 가치(Policy Value)로 수렴할 수 있다.

최초 방문 방식과 모든 방문 방식은 모두 충분한 대표성을 갖는 관측값이 수집되면 경험적 평균(Empirical Average)이 기댓값에 접근한다는 통계적 원리(Statistical Principle)에 기반한다. 두 방식은 서로 다른 수와 분포의 관측값을 사용하기 때문에 유한 표본 특성(Finite-Sample Behavior)이 달라질 수 있다. 어느 한 접근법이 항상 우수한 것은 아니며, 상대적인 성능은 에피소드 구조(Episode Structure), 상태 방문 빈도(State Visitation Frequency), 반환값의 변동성(Return Variability)에 따라 달라진다.

기본적인 구현에서는 상태 가치 테이블(State-Value Table), 누적 반환값 테이블(Cumulative Return Table), 방문 횟수 테이블(Visitation Count Table)을 유지한다. 각 에피소드가 종료되면 알고리즘은 관련 반환값을 계산하고 방문한 상태의 누적 통계값(Accumulated Statistics)을 갱신한다. 누적 반환값을 해당 방문 횟수로 나누면 추정된 상태 가치(Estimated State Value)를 얻을 수 있다. 방문하지 않은 상태는 적절한 경험이 확보될 때까지 초기 추정값(Initial Estimate)을 유지한다.

점진적 평균 계산(Incremental Averaging)은 모든 과거 반환값을 저장하는 방식보다 메모리 효율성(Memory Efficiency)이 높은 대안을 제공한다. 각 가치 추정값은 새롭게 관측된 반환값과 현재 추정값의 차이에 방문 횟수의 역수(Reciprocal)를 곱한 값을 더하여 갱신한다. 이러한 방식은 개별적인 과거 관측값을 유지하지 않고도 동일한 산술 평균(Arithmetic Average)을 생성하므로 테이블 기반 몬테카를로 예측(Tabular Monte Carlo Prediction)을 계산 측면에서 실용적으로 구현할 수 있게 한다.

방문 횟수의 역수 대신 고정 학습률(Constant Learning Rate)을 사용할 수도 있다. 이러한 방식은 최근 관측값에 상대적으로 높은 중요도를 부여하며, 환경 조건이나 정책의 변화에 따라 추정값이 적응하도록 지원한다. 그러나 고정 학습률은 일반적으로 정상 확률적 환경(Stationary Stochastic Environment)에서 지속적인 변동(Persistent Fluctuation)을 발생시킨다. 따라서 고정된 정책(Fixed Policy)을 평가하는 경우 표본 평균(Sample Averaging)이 자연스러운 기준 방법(Baseline Method)이 된다.

몬테카를로 예측은 상태 가치 함수뿐만 아니라 행동 가치 함수(Action-Value Function)도 추정할 수 있다. 행동 가치 함수는 주어진 상태에서 특정 행동을 수행한 이후 평가 대상 정책을 따를 때 획득할 것으로 기대되는 반환값을 나타낸다. 이러한 가치를 추정하려면 개별 상태-행동 쌍에 대한 충분한 관측값이 필요하다. 이러한 확장은 명시적인 환경 모델(Explicit Environment Model) 없이 몬테카를로 제어(Monte Carlo Control)를 구현하기 위한 기반을 제공한다.

몬테카를로 예측의 정확도(Accuracy)는 경험의 포괄 범위(Experience Coverage)에 크게 의존한다. 결정론적 정책(Deterministic Policy)은 특정 행동이나 상태가 관측되는 것을 방해할 수 있으며, 이로 인해 해당 가치가 알려지지 않은 상태로 남을 수 있다. 확률적 정책(Stochastic Policy)은 대안 행동(Alternative Action)에 0이 아닌 선택 확률을 부여하여 경험의 포괄 범위를 확대할 수 있다. 다만 이렇게 생성된 가치 추정값은 관련 없는 최적 정책(Optimal Policy)이 아니라 실제로 평가하는 정책의 가치를 나타낸다.

시간차 학습(Temporal Difference Learning)과 달리, 몬테카를로 예측은 기존에 추정된 후속 상태 가치(Successor-State Value)를 이용하는 부트스트래핑(Bootstrapping)을 수행하지 않는다. 학습 목표값(Learning Target)은 완전하게 관측된 반환값으로 구성되므로 부정확한 부트스트랩 목표값(Bootstrap Target)에서 직접적으로 발생하는 오차를 방지할 수 있다. 그러나 환경의 무작위성(Environmental Randomness), 확률적 행동 선택(Stochastic Action Selection), 지연 보상(Delayed Reward)은 상당한 분산(Variance)을 발생시킬 수 있으며, 특히 에피소드에 많은 상태 전이가 포함될 때 이러한 문제가 심화된다.

프로즌레이크 벤치마크(FrozenLake Benchmark)는 WG-RL-01 저장소(Repository)의 D03 알고리즘을 통해 몬테카를로 예측을 구현하기 위한 실용적인 환경을 제공한다. 결정론적 4×4 및 8×8 환경 구성은 통제된 테이블 기반 실험(Tabular Experiment)을 지원하며, 확률적 정책은 다양한 궤적을 생성한다. 고정된 평가 정책(Evaluation Policy), 일관된 할인 계수, 명시적인 종료 처리(Termination Handling)는 재현 가능한 실험적 기반(Reproducible Experimental Foundation)을 확립한다.

구현 과정에서 에이전트는 에피소드를 생성하고 보상을 역방향으로 처리하여 할인 반환값을 효율적으로 계산한다. 최초 방문 갱신(First-Visit Update)은 역방향 처리 과정에서 처음 발견되는 상태가 아니라 시간 순서상 가장 먼저 등장한 상태를 식별해야 한다. 또한 불완전한 궤적(Incomplete Trajectory)이 반드시 완전한 몬테카를로 반환값(Monte Carlo Return)을 제공하는 것은 아니므로, 실제 종료(Termination)와 시간 제한에 의한 중단(Time-Limit Truncation)을 구분해야 한다.

실험적 평가(Experimental Evaluation)에서는 동일한 정책에 대해 동적 계획법으로 획득한 기준 가치 함수(Reference Value Function)와 추정된 상태 가치 함수를 비교할 수 있다. 평균 절대 오차(Mean Absolute Error, MAE), 평균 제곱근 오차(Root Mean Squared Error, RMSE), 방문 횟수(Visitation Count), 수렴 곡선(Convergence Curve)은 유용한 정량적 측정 지표(Quantitative Metric)를 제공한다. 여러 난수 시드(Random Seed)를 사용하면 체계적인 알고리즘 특성과 표본화 변동성을 구분할 수 있으며, 최초 방문 추정과 모든 방문 추정의 비교를 통해 실질적인 상충 관계(Trade-Off)를 파악할 수 있다.

몬테카를로 예측은 완전하게 표본화된 에피소드를 의미 있는 가치 추정값으로 변환함으로써 통계적 추정(Statistical Estimation)과 강화학습 사이의 직접적인 연결 관계를 확립한다. 구현의 단순성(Simplicity), 모델 독립성(Model Independence), 부트스트래핑의 부재는 몬테카를로 예측을 중요한 고전적 학습 알고리즘(Classical Learning Algorithm)으로 자리매김하게 한다. 이러한 구현 방식과 한계점을 이해하는 것은 몬테카를로 제어, 오프 정책 평가(Off-Policy Evaluation), 시간차 예측(Temporal Difference Prediction)을 학습하기 위한 핵심적인 기반이 된다.

## 04.02 Monte Carlo Control [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

Monte Carlo Control is a model-free reinforcement learning method that seeks to discover an optimal policy through repeated interaction with an environment. While Monte Carlo Prediction estimates the value function of a specified policy, Monte Carlo Control combines policy evaluation with policy improvement. The agent progressively improves its decisions by analyzing observed returns and adjusting its action selection strategy.

The primary objective of Monte Carlo Control is to estimate the optimal action-value function, which represents the maximum expected return obtainable by taking a particular action in a given state and subsequently behaving optimally. Unlike state-value estimation alone, action-value estimation allows the agent to compare available actions directly without requiring knowledge of environmental transition probabilities.

Monte Carlo Control follows the principle of Generalized Policy Iteration (GPI), in which policy evaluation and policy improvement continuously interact. Policy evaluation estimates the action values associated with current behavior, while policy improvement modifies action selection based on these estimates. Repeated interaction between these processes gradually moves the agent toward more effective decision-making behavior.

During the policy evaluation phase, the agent generates complete episodes by following its current behavior policy. Each episode contains a sequence of states, actions, and rewards collected until termination. The algorithm calculates discounted returns and associates them with the corresponding state-action pairs. These observations provide empirical estimates of the long-term consequences of individual decisions.

Policy improvement uses the estimated action-value function to identify actions that are expected to produce higher cumulative rewards. A greedy policy selects an action with the highest estimated value in each state. However, exclusively greedy action selection can prevent the agent from discovering better alternatives, particularly during early learning when action-value estimates are incomplete or inaccurate.

The exploration-exploitation trade-off is therefore a central consideration in Monte Carlo Control. Exploration enables the agent to investigate unfamiliar actions and collect additional experience, while exploitation allows it to utilize existing knowledge to maximize expected rewards. An effective control strategy must maintain sufficient exploration while progressively increasing the probability of selecting high-value actions.

The epsilon-greedy policy provides a practical mechanism for balancing exploration and exploitation. With probability epsilon, the agent selects an action uniformly from the available action set, while with the remaining probability it selects a greedy action. This strategy ensures that alternative actions retain a nonzero selection probability whenever epsilon remains positive, supporting broader experience coverage.

Exploring Starts is a theoretical approach that ensures every state-action pair has a nonzero probability of being selected at the beginning of an episode. Under suitable assumptions, this provides the coverage required for Monte Carlo Control to discover optimal behavior. However, many practical environments do not allow arbitrary initialization of states and actions, making Exploring Starts difficult to implement directly.

On-policy Monte Carlo Control addresses this limitation by evaluating and improving the same policy used to generate experience. An epsilon-soft policy maintains a positive probability of selecting every available action. Through repeated return estimation and epsilon-greedy improvement, the algorithm can approach an optimal policy within the epsilon-soft policy class while maintaining continued exploration.

A fixed exploration probability maintains persistent exploratory behavior but generally prevents convergence to a fully greedy optimal policy. Greedy in the Limit with Infinite Exploration (GLIE) addresses this issue by gradually reducing exploration while ensuring that relevant state-action pairs continue to receive infinitely many visits. Under appropriate theoretical conditions, this supports convergence toward optimal action values.

First-visit Monte Carlo Control updates each state-action pair using the return associated with its earliest occurrence in an episode. Every-visit Monte Carlo Control instead incorporates returns from all occurrences. Both approaches estimate action values through sampled experience, but their finite-sample performance can differ because repeated visits within an episode may introduce correlated observations.

Incremental averaging enables action-value estimates to be updated without storing all historical returns. The algorithm maintains a visitation count for each state-action pair and adjusts its estimated value according to the difference between the observed return and the current estimate. This approach reduces memory requirements and provides an efficient implementation for environments with finite state and action spaces.

Off-policy Monte Carlo Control separates the behavior policy responsible for generating experience from the target policy being optimized. This separation allows exploratory behavior to provide information about a potentially greedy target policy. Importance sampling compensates for differences between the two policies by weighting observed returns according to their relative trajectory probabilities, subject to appropriate coverage conditions.

A major limitation of Monte Carlo Control is the potentially high variance of complete episode returns. Delayed rewards, long trajectories, and stochastic transitions can make individual observations unreliable indicators of expected action quality. Off-policy importance sampling may further increase variance. Consequently, substantial experience may be required before action-value estimates and policy decisions become sufficiently stable.

The FrozenLake benchmark provides a controlled environment for implementing Monte Carlo Control through the D05 algorithm in the WG-RL-01 repository. Deterministic 4x4 and 8x8 configurations allow the agent to learn navigation policies through sampled episodes. Sparse terminal rewards create meaningful exploration challenges, while tabular action-value representations make policy improvement transparent and measurable.

A practical implementation initializes an action-value table and visitation counts, generates episodes using an exploratory policy, calculates discounted returns backward, and updates visited state-action pairs. First-visit implementations must correctly identify the earliest chronological occurrence of each pair. The policy is subsequently improved using updated action values, while genuine termination and time-limit truncation are handled separately.

Experimental evaluation should compare the learned policy with reference solutions obtained through Dynamic Programming under matching environment configurations and discount factors. Success rate, average return, episode length, action-value estimation error, and convergence curves provide complementary performance measurements. Multiple random seeds and independent evaluation episodes help establish reproducibility and distinguish learning progress from exploration effects.

Monte Carlo Control establishes a fundamental connection between experience-based value estimation and autonomous policy optimization. Its model-free structure demonstrates how effective behavior can emerge without explicit knowledge of environmental dynamics or neural network architectures. Its exploration requirements, return variance, and delayed updates also motivate subsequent developments in Temporal Difference Control, including SARSA and Q-Learning.

몬테카를로 제어(Monte Carlo Control)는 환경(Environment)과의 반복적인 상호작용을 통해 최적 정책(Optimal Policy)을 발견하는 모델 프리 강화학습(Model-Free Reinforcement Learning) 방법이다. 몬테카를로 예측(Monte Carlo Prediction)이 지정된 정책의 가치 함수(Value Function)를 추정하는 데 중점을 두는 반면, 몬테카를로 제어는 정책 평가(Policy Evaluation)와 정책 개선(Policy Improvement)을 결합한다. 에이전트(Agent)는 관측된 반환값(Return)을 분석하고 행동 선택 전략(Action Selection Strategy)을 조정함으로써 의사결정 능력을 점진적으로 개선한다.

몬테카를로 제어의 주요 목적은 최적 행동 가치 함수(Optimal Action-Value Function)를 추정하는 것이다. 이는 주어진 상태에서 특정 행동을 수행한 이후 최적의 행동 방식을 따를 때 획득할 수 있는 최대 기대 반환값(Maximum Expected Return)을 나타낸다. 상태 가치 추정(State-Value Estimation)만을 사용하는 방식과 달리, 행동 가치 추정(Action-Value Estimation)은 환경의 상태 전이 확률(State Transition Probability)에 대한 지식 없이도 에이전트가 사용 가능한 행동들을 직접 비교할 수 있도록 한다.

몬테카를로 제어는 정책 평가와 정책 개선이 지속적으로 상호작용하는 일반화된 정책 반복(Generalized Policy Iteration, GPI)의 원리를 따른다. 정책 평가는 현재 행동 방식과 관련된 행동 가치(Action Value)를 추정하며, 정책 개선은 이러한 추정값을 기반으로 행동 선택 방식을 수정한다. 두 과정의 반복적인 상호작용을 통해 에이전트는 점진적으로 더욱 효과적인 의사결정 행동(Decision-Making Behavior)에 접근한다.

정책 평가 단계에서 에이전트는 현재의 행동 정책(Behavior Policy)을 따라 완전한 에피소드(Complete Episode)를 생성한다. 각 에피소드는 종료 시점까지 수집된 상태(State), 행동(Action), 보상(Reward)의 시퀀스(Sequence)를 포함한다. 알고리즘은 할인 반환값(Discounted Return)을 계산하고 이를 해당 상태-행동 쌍(State-Action Pair)과 연결한다. 이러한 관측값은 개별 의사결정이 장기적으로 가져오는 결과에 대한 경험적 추정값(Empirical Estimate)을 제공한다.

정책 개선은 추정된 행동 가치 함수를 사용하여 더 높은 누적 보상(Cumulative Reward)을 생성할 것으로 기대되는 행동을 식별한다. 탐욕적 정책(Greedy Policy)은 각 상태에서 가장 높은 추정 가치를 가진 행동을 선택한다. 그러나 탐욕적 행동 선택(Greedy Action Selection)에만 의존하면 에이전트가 더 우수한 대안을 발견하지 못할 수 있으며, 특히 행동 가치 추정값이 불완전하거나 부정확한 초기 학습 단계에서 이러한 문제가 발생할 수 있다.

따라서 탐험과 활용의 상충 관계(Exploration-Exploitation Trade-Off)는 몬테카를로 제어의 핵심적인 고려사항이다. 탐험(Exploration)은 에이전트가 익숙하지 않은 행동을 조사하고 추가적인 경험을 수집하도록 하며, 활용(Exploitation)은 기존 지식을 사용하여 기대 보상(Expected Reward)을 최대화하도록 한다. 효과적인 제어 전략(Control Strategy)은 충분한 탐험을 유지하면서 높은 가치를 가진 행동을 선택할 확률을 점진적으로 증가시켜야 한다.

엡실론 탐욕적 정책(Epsilon-Greedy Policy)은 탐험과 활용 사이의 균형을 유지하기 위한 실용적인 메커니즘(Mechanism)을 제공한다. 에이전트는 엡실론(Epsilon)의 확률로 사용 가능한 행동 집합(Action Set)에서 균등하게 행동을 선택하며, 나머지 확률로 탐욕적 행동(Greedy Action)을 선택한다. 이러한 전략은 엡실론이 양수로 유지되는 동안 대안 행동들이 0이 아닌 선택 확률을 갖도록 보장하여 더욱 넓은 경험 포괄 범위(Experience Coverage)를 확보하도록 지원한다.

탐험적 시작(Exploring Starts)은 에피소드가 시작될 때 모든 상태-행동 쌍이 0이 아닌 확률로 선택될 수 있도록 보장하는 이론적 접근법(Theoretical Approach)이다. 적절한 가정하에서 이러한 방식은 몬테카를로 제어가 최적 행동(Optimal Behavior)을 발견하는 데 필요한 경험 포괄 범위를 제공한다. 그러나 많은 실제 환경에서는 상태와 행동을 임의로 초기화하는 것이 허용되지 않기 때문에 탐험적 시작을 직접 구현하기 어렵다.

온 정책 몬테카를로 제어(On-Policy Monte Carlo Control)는 경험을 생성하는 데 사용되는 정책 자체를 평가하고 개선함으로써 이러한 한계를 해결한다. 엡실론 소프트 정책(Epsilon-Soft Policy)은 사용 가능한 모든 행동이 양의 선택 확률을 갖도록 유지한다. 반복적인 반환값 추정(Return Estimation)과 엡실론 탐욕적 개선(Epsilon-Greedy Improvement)을 통해 알고리즘은 지속적인 탐험을 유지하면서 엡실론 소프트 정책 집합(Epsilon-Soft Policy Class) 내에서 최적 정책에 접근할 수 있다.

고정된 탐험 확률(Fixed Exploration Probability)은 지속적인 탐험 행동을 유지하지만, 일반적으로 완전한 탐욕적 최적 정책(Greedy Optimal Policy)으로의 수렴을 제한한다. 무한 탐험을 통한 극한에서의 탐욕성(Greedy in the Limit with Infinite Exploration, GLIE)은 관련 상태-행동 쌍이 무한히 방문되도록 보장하면서 탐험을 점진적으로 감소시켜 이러한 문제를 해결한다. 적절한 이론적 조건(Theoretical Condition)에서는 이를 통해 최적 행동 가치(Optimal Action Value)로의 수렴을 지원할 수 있다.

최초 방문 몬테카를로 제어(First-Visit Monte Carlo Control)는 하나의 에피소드에서 각 상태-행동 쌍이 시간 순서상 처음 등장했을 때의 반환값을 사용하여 해당 가치를 갱신한다. 반면, 모든 방문 몬테카를로 제어(Every-Visit Monte Carlo Control)는 모든 방문에서 발생한 반환값을 반영한다. 두 접근법 모두 표본화된 경험(Sampled Experience)을 통해 행동 가치를 추정하지만, 하나의 에피소드 내에서 반복적인 방문이 상관된 관측값(Correlated Observation)을 발생시킬 수 있으므로 유한 표본 성능(Finite-Sample Performance)은 서로 다를 수 있다.

점진적 평균 계산(Incremental Averaging)은 모든 과거 반환값을 저장하지 않고도 행동 가치 추정값을 갱신할 수 있도록 한다. 알고리즘은 각 상태-행동 쌍에 대한 방문 횟수(Visitation Count)를 유지하고, 관측된 반환값과 현재 추정값 사이의 차이를 기반으로 추정 가치를 조정한다. 이러한 접근법은 메모리 요구사항(Memory Requirement)을 감소시키며, 유한한 상태 공간(State Space)과 행동 공간(Action Space)을 가진 환경에서 효율적인 구현을 제공한다.

오프 정책 몬테카를로 제어(Off-Policy Monte Carlo Control)는 경험을 생성하는 행동 정책과 최적화 대상인 목표 정책(Target Policy)을 분리한다. 이러한 분리를 통해 탐험적 행동(Exploratory Behavior)으로부터 잠재적으로 탐욕적인 목표 정책에 대한 정보를 획득할 수 있다. 중요도 표본추출(Importance Sampling)은 적절한 경험 포괄 조건(Coverage Condition)하에서 두 정책의 상대적인 궤적 확률(Trajectory Probability)에 따라 관측된 반환값에 가중치를 부여함으로써 정책 간 차이를 보정한다.

몬테카를로 제어의 주요 한계는 완전한 에피소드 반환값(Episode Return)에서 높은 분산(Variance)이 발생할 가능성이 있다는 것이다. 지연 보상(Delayed Reward), 긴 궤적(Long Trajectory), 확률적 상태 전이(Stochastic State Transition)는 개별 관측값이 기대 행동 품질(Expected Action Quality)을 신뢰성 있게 나타내기 어렵게 만들 수 있다. 오프 정책 중요도 표본추출(Off-Policy Importance Sampling)은 이러한 분산을 더욱 증가시킬 수 있다. 따라서 행동 가치 추정값과 정책 결정이 충분히 안정화되기까지 상당한 양의 경험이 필요할 수 있다.

프로즌레이크 벤치마크(FrozenLake Benchmark)는 WG-RL-01 저장소(Repository)의 D05 알고리즘을 통해 몬테카를로 제어를 구현하기 위한 통제된 환경(Controlled Environment)을 제공한다. 결정론적 4×4 및 8×8 환경 구성은 에이전트가 표본화된 에피소드를 통해 주행 정책(Navigation Policy)을 학습하도록 한다. 희소 종료 보상(Sparse Terminal Reward)은 의미 있는 탐험 문제를 형성하며, 테이블 기반 행동 가치 표현(Tabular Action-Value Representation)은 정책 개선 과정을 투명하고 측정 가능하게 만든다.

실용적인 구현(Practical Implementation)에서는 행동 가치 테이블(Action-Value Table)과 방문 횟수를 초기화하고, 탐험적 정책(Exploratory Policy)을 사용하여 에피소드를 생성하며, 할인 반환값을 역방향으로 계산하고 방문한 상태-행동 쌍을 갱신한다. 최초 방문 방식의 구현에서는 각 상태-행동 쌍이 시간 순서상 가장 먼저 등장한 위치를 정확하게 식별해야 한다. 이후 갱신된 행동 가치를 사용하여 정책을 개선하며, 실제 종료(Termination)와 시간 제한에 의한 중단(Time-Limit Truncation)은 별도로 처리한다.

실험적 평가(Experimental Evaluation)에서는 동일한 환경 구성(Environment Configuration)과 할인 계수(Discount Factor)를 적용하여 학습된 정책을 동적 계획법(Dynamic Programming)으로 획득한 기준 해(Reference Solution)와 비교해야 한다. 성공률(Success Rate), 평균 반환값(Average Return), 에피소드 길이(Episode Length), 행동 가치 추정 오차(Action-Value Estimation Error), 수렴 곡선(Convergence Curve)은 상호 보완적인 성능 측정 지표(Performance Metric)를 제공한다. 여러 난수 시드(Random Seed)와 독립적인 평가 에피소드(Evaluation Episode)를 사용하면 재현성(Reproducibility)을 확보하고 학습 진행 상황과 탐험 효과(Exploration Effect)를 구분하는 데 도움이 된다.

몬테카를로 제어는 경험 기반 가치 추정(Experience-Based Value Estimation)과 자율적 정책 최적화(Autonomous Policy Optimization) 사이의 근본적인 연결 관계를 확립한다. 모델 프리 구조(Model-Free Structure)는 환경 동역학(Environment Dynamics)에 대한 명시적인 지식이나 신경망 아키텍처(Neural Network Architecture) 없이도 효과적인 행동이 형성될 수 있음을 보여준다. 또한 탐험 요구사항(Exploration Requirement), 반환값 분산(Return Variance), 지연된 갱신(Delayed Update)이라는 특성은 SARSA와 큐 러닝(Q-Learning)을 포함한 이후의 시간차 제어(Temporal Difference Control) 방법이 발전하게 된 중요한 배경을 제공한다.

## 04.03 On Policy vs Off Policy MC

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

On-policy and off-policy Monte Carlo methods represent two fundamental approaches to learning value functions and improving policies from sampled episodes. Their primary distinction concerns the relationship between the policy that generates experience and the policy being evaluated or optimized. Understanding this distinction is essential for designing reinforcement learning algorithms that balance exploration, exploitation, and experience utilization.

In on-policy Monte Carlo learning, the agent evaluates or improves the same policy that it uses to interact with the environment. States, actions, rewards, and complete episode returns are generated directly according to the evaluated policy. Consequently, the collected experience naturally reflects the behavior being learned, eliminating the need for statistical corrections caused by differences between sampling and evaluation policies.

On-policy Monte Carlo Prediction estimates the expected return of a fixed policy by averaging observed returns associated with states or state-action pairs. On-policy Monte Carlo Control extends this process by repeatedly improving the policy using estimated action values. As the policy changes, subsequent episodes reflect its updated behavior, creating a continuous interaction between experience generation, evaluation, and improvement.

Exploration remains necessary in on-policy learning because an exclusively greedy policy may repeatedly select actions whose values were overestimated during early training. Epsilon-greedy and epsilon-soft policies address this limitation by maintaining positive probabilities for alternative actions. These strategies enable the agent to investigate unfamiliar decisions while exploiting its current knowledge of expected returns.

A fixed positive exploration probability allows on-policy Monte Carlo Control to maintain broad action coverage but generally limits optimization to the corresponding soft policy class. Gradually decreasing exploration can support convergence toward greedy optimal behavior when sufficient state-action visitation is preserved. This relationship is formalized through the Greedy in the Limit with Infinite Exploration (GLIE) conditions.

Off-policy Monte Carlo learning introduces a separation between the behavior policy and the target policy. The behavior policy determines which actions are executed during experience collection, while the target policy specifies the behavior being evaluated or optimized. This separation allows an agent to learn about one decision-making strategy using trajectories generated by another, potentially more exploratory strategy.

The distinction between these policies creates a statistical challenge because returns collected under the behavior policy do not generally follow the probability distribution associated with the target policy. Directly averaging such returns can produce biased estimates of target-policy values. Off-policy Monte Carlo methods address this mismatch through statistical correction techniques, most commonly importance sampling.

Importance sampling adjusts observed returns using the ratio between the probabilities of a sampled trajectory under the target policy and the behavior policy. For a given trajectory segment, this ratio is calculated by multiplying the corresponding action probability ratios across its time steps. Environmental transition probabilities cancel because both policies operate within the same underlying Markov Decision Process.

The coverage condition is essential for valid off-policy learning. Whenever the target policy assigns a positive probability to an action in a particular state, the behavior policy must also assign a positive probability to that action. Without this condition, relevant target-policy trajectories may never appear in the collected experience, making their expected returns impossible to estimate reliably through importance sampling alone.

Ordinary importance sampling estimates target-policy values by averaging importance-weighted returns over the number of sampled observations. Under appropriate conditions, it provides unbiased estimates for fixed-policy evaluation. However, large probability ratios can cause individual observations to dominate the average, resulting in substantial variance, unstable estimates, and potentially slow convergence.

Weighted importance sampling normalizes importance-weighted returns by the cumulative sum of their importance weights rather than by the number of observations. This normalization often produces more stable estimates and reduces the influence of extreme weights. Although the resulting estimator is generally biased for finite samples, it can converge to the correct target-policy value under suitable statistical conditions.

Trajectory length strongly influences the variance of importance sampling. Because the trajectory weight is constructed by multiplying multiple probability ratios, long episodes can produce extremely large or small weights. When the target policy is deterministic, trajectories containing incompatible actions may receive zero weight. Per-decision importance sampling can reduce unnecessary weighting by considering only the ratios relevant to each reward.

Off-policy Monte Carlo Control commonly uses an exploratory behavior policy to collect episodes while improving a greedy target policy. The algorithm estimates target-policy action values through weighted returns and updates the target policy according to these estimates. This arrangement allows exploration to continue independently of the policy intended for optimal execution, although sufficient coverage and convergence conditions remain necessary.

Experience reuse is an important potential advantage of off-policy learning. Previously recorded episodes, trajectories generated by alternative controllers, and experience collected under earlier policies may contribute to target-policy evaluation. However, reliable reuse requires adequate coverage, knowledge of relevant behavior-policy probabilities, and consistent environmental dynamics. Off-policy learning does not automatically make arbitrary historical data suitable for training.

The FrozenLake benchmark provides a controlled setting for comparing on-policy and off-policy Monte Carlo methods. An epsilon-greedy behavior policy can generate diverse navigation trajectories, while a greedy target policy represents the behavior being optimized. Deterministic 4x4 and 8x8 configurations allow researchers to examine how policy differences, sparse rewards, trajectory lengths, and importance weights influence learning performance.

Experimental comparisons should maintain consistent environment configurations, discount factors, initialization procedures, and interaction budgets. Reference values obtained through Dynamic Programming can support quantitative evaluation of estimation accuracy. Average return, success rate, root mean squared value error, importance-weight distributions, and effective sample size provide complementary measurements of performance and statistical stability.

On-policy Monte Carlo methods offer conceptual simplicity and direct consistency between experience collection and policy evaluation, while off-policy methods provide greater flexibility in separating exploration from optimization. Neither approach is universally more sample-efficient or reliable. Their relative effectiveness depends on policy similarity, state-action coverage, trajectory length, and return variance, establishing an essential foundation for understanding SARSA, Q-Learning, and subsequent Temporal Difference methods.

온 정책 몬테카를로 방법(On-Policy Monte Carlo Methods)과 오프 정책 몬테카를로 방법(Off-Policy Monte Carlo Methods)은 표본화된 에피소드(Sampled Episode)로부터 가치 함수(Value Function)를 학습하고 정책(Policy)을 개선하기 위한 두 가지 기본적인 접근법이다. 두 방법의 주요 차이점은 경험을 생성하는 정책과 평가 또는 최적화 대상 정책 사이의 관계에 있다. 이러한 차이를 이해하는 것은 탐험(Exploration), 활용(Exploitation), 경험 활용(Experience Utilization) 사이의 균형을 유지하는 강화학습(Reinforcement Learning) 알고리즘을 설계하는 데 필수적이다.

온 정책 몬테카를로 학습(On-Policy Monte Carlo Learning)에서 에이전트(Agent)는 환경(Environment)과 상호작용하는 데 사용하는 정책 자체를 평가하거나 개선한다. 상태(State), 행동(Action), 보상(Reward), 완전한 에피소드 반환값(Complete Episode Return)은 평가 대상 정책에 따라 직접 생성된다. 따라서 수집된 경험은 학습 대상 행동을 자연스럽게 반영하며, 표본화 정책(Sampling Policy)과 평가 정책(Evaluation Policy) 사이의 차이로 인해 발생하는 통계적 보정(Statistical Correction)의 필요성을 제거한다.

온 정책 몬테카를로 예측(On-Policy Monte Carlo Prediction)은 상태 또는 상태-행동 쌍(State-Action Pair)과 관련된 관측 반환값(Observed Return)의 평균을 계산하여 고정된 정책(Fixed Policy)의 기대 반환값(Expected Return)을 추정한다. 온 정책 몬테카를로 제어(On-Policy Monte Carlo Control)는 추정된 행동 가치(Action Value)를 사용하여 정책을 반복적으로 개선함으로써 이러한 과정을 확장한다. 정책이 변경되면 이후 에피소드는 갱신된 행동 방식을 반영하며, 경험 생성(Experience Generation), 정책 평가(Policy Evaluation), 정책 개선(Policy Improvement) 사이의 지속적인 상호작용을 형성한다.

온 정책 학습(On-Policy Learning)에서도 탐험은 필수적이다. 완전히 탐욕적인 정책(Greedy Policy)은 초기 학습 과정에서 가치가 과대 추정된 행동을 반복적으로 선택할 수 있기 때문이다. 엡실론 탐욕적 정책(Epsilon-Greedy Policy)과 엡실론 소프트 정책(Epsilon-Soft Policy)은 대안 행동(Alternative Action)에 양의 선택 확률을 유지함으로써 이러한 한계를 해결한다. 이러한 전략은 에이전트가 기대 반환값에 대한 현재 지식을 활용하면서 익숙하지 않은 의사결정을 탐색할 수 있도록 한다.

고정된 양의 탐험 확률(Fixed Positive Exploration Probability)은 온 정책 몬테카를로 제어가 광범위한 행동 포괄 범위(Action Coverage)를 유지하도록 하지만, 일반적으로 최적화 범위를 해당 소프트 정책 집합(Soft Policy Class)으로 제한한다. 충분한 상태-행동 방문(State-Action Visitation)이 유지되는 조건에서 탐험을 점진적으로 감소시키면 탐욕적 최적 행동(Greedy Optimal Behavior)으로의 수렴을 지원할 수 있다. 이러한 관계는 무한 탐험을 통한 극한에서의 탐욕성(Greedy in the Limit with Infinite Exploration, GLIE) 조건을 통해 정형화된다.

오프 정책 몬테카를로 학습(Off-Policy Monte Carlo Learning)은 행동 정책(Behavior Policy)과 목표 정책(Target Policy)을 분리한다. 행동 정책은 경험 수집(Experience Collection) 과정에서 실행할 행동을 결정하며, 목표 정책은 평가하거나 최적화할 행동 방식을 정의한다. 이러한 분리를 통해 에이전트는 하나의 의사결정 전략(Decision-Making Strategy)에 대해 학습하면서도, 다른 정책이나 잠재적으로 더욱 탐험적인 전략을 통해 생성된 궤적(Trajectory)을 활용할 수 있다.

두 정책 사이의 차이는 통계적 문제(Statistical Challenge)를 발생시킨다. 행동 정책에 따라 수집된 반환값은 일반적으로 목표 정책과 관련된 확률 분포(Probability Distribution)를 따르지 않기 때문이다. 이러한 반환값의 평균을 직접 계산하면 목표 정책 가치(Target-Policy Value)에 대한 편향된 추정값(Biased Estimate)이 생성될 수 있다. 오프 정책 몬테카를로 방법은 통계적 보정 기법(Statistical Correction Technique), 특히 중요도 표본추출(Importance Sampling)을 사용하여 이러한 불일치를 해결한다.

중요도 표본추출은 표본화된 궤적(Sampled Trajectory)이 목표 정책과 행동 정책에서 발생할 확률의 비율을 사용하여 관측 반환값을 조정한다. 주어진 궤적 구간(Trajectory Segment)에 대한 이러한 비율은 각 시점(Time Step)에 해당하는 행동 확률 비율(Action Probability Ratio)을 곱하여 계산한다. 두 정책이 동일한 기반 마르코프 결정 과정(Markov Decision Process, MDP)에서 동작하므로 환경의 상태 전이 확률(State Transition Probability)은 비율 계산 과정에서 상쇄된다.

포괄 조건(Coverage Condition)은 유효한 오프 정책 학습을 위한 필수 조건이다. 목표 정책이 특정 상태에서 어떤 행동에 양의 선택 확률을 부여한다면, 행동 정책 역시 해당 행동에 양의 선택 확률을 부여해야 한다. 이러한 조건이 충족되지 않으면 관련 목표 정책 궤적(Target-Policy Trajectory)이 수집된 경험에 전혀 나타나지 않을 수 있으며, 중요도 표본추출만으로는 해당 기대 반환값을 신뢰성 있게 추정할 수 없다.

일반 중요도 표본추출(Ordinary Importance Sampling)은 중요도 가중 반환값(Importance-Weighted Return)의 합을 표본화된 관측값의 수로 나누어 목표 정책의 가치를 추정한다. 적절한 조건에서는 고정 정책 평가(Fixed-Policy Evaluation)에 대해 비편향 추정값(Unbiased Estimate)을 제공한다. 그러나 큰 확률 비율(Probability Ratio)은 개별 관측값이 평균에 지나치게 큰 영향을 미치도록 하여 상당한 분산(Variance), 불안정한 추정값(Unstable Estimate), 잠재적으로 느린 수렴(Slow Convergence)을 발생시킬 수 있다.

가중 중요도 표본추출(Weighted Importance Sampling)은 중요도 가중 반환값을 관측값의 개수가 아닌 중요도 가중치(Importance Weight)의 누적 합으로 정규화한다. 이러한 정규화(Normalization)는 일반적으로 더욱 안정적인 추정값을 생성하고 극단적인 가중치(Extreme Weight)의 영향을 감소시킨다. 결과적으로 생성된 추정량(Estimator)은 유한 표본(Finite Sample)에서 일반적으로 편향을 갖지만, 적절한 통계적 조건(Statistical Condition)에서는 올바른 목표 정책 가치로 수렴할 수 있다.

궤적 길이(Trajectory Length)는 중요도 표본추출의 분산에 큰 영향을 미친다. 궤적 가중치(Trajectory Weight)는 여러 확률 비율을 곱하여 구성되므로 긴 에피소드에서는 극단적으로 크거나 작은 가중치가 발생할 수 있다. 목표 정책이 결정론적 정책(Deterministic Policy)인 경우, 목표 정책과 일치하지 않는 행동을 포함한 궤적에는 0의 가중치가 부여될 수 있다. 의사결정별 중요도 표본추출(Per-Decision Importance Sampling)은 각 보상과 관련된 확률 비율만 고려하여 불필요한 가중치 적용을 감소시킬 수 있다.

오프 정책 몬테카를로 제어(Off-Policy Monte Carlo Control)는 일반적으로 탐험적 행동 정책(Exploratory Behavior Policy)을 사용하여 에피소드를 수집하면서 탐욕적 목표 정책(Greedy Target Policy)을 개선한다. 알고리즘은 가중 반환값(Weighted Return)을 통해 목표 정책의 행동 가치를 추정하고, 이러한 추정값에 따라 목표 정책을 갱신한다. 이러한 구성은 최적 실행(Optimal Execution)을 목적으로 하는 정책과 독립적으로 탐험을 지속할 수 있도록 하지만, 충분한 경험 포괄 범위와 수렴 조건(Convergence Condition)은 여전히 필요하다.

경험 재사용(Experience Reuse)은 오프 정책 학습의 중요한 잠재적 장점이다. 이전에 기록된 에피소드, 다른 제어기(Alternative Controller)에 의해 생성된 궤적, 과거 정책에 따라 수집된 경험은 목표 정책 평가에 기여할 수 있다. 그러나 신뢰성 있는 경험 재사용을 위해서는 충분한 경험 포괄 범위, 관련 행동 정책 확률(Behavior-Policy Probability)에 대한 지식, 일관된 환경 동역학(Environment Dynamics)이 필요하다. 오프 정책 학습이 임의의 과거 데이터(Historical Data)를 자동으로 학습에 적합하게 만드는 것은 아니다.

프로즌레이크 벤치마크(FrozenLake Benchmark)는 온 정책 및 오프 정책 몬테카를로 방법을 비교하기 위한 통제된 실험 환경(Controlled Experimental Environment)을 제공한다. 엡실론 탐욕적 행동 정책(Epsilon-Greedy Behavior Policy)은 다양한 주행 궤적(Navigation Trajectory)을 생성할 수 있으며, 탐욕적 목표 정책은 최적화 대상 행동 방식을 나타낸다. 결정론적 4×4 및 8×8 환경 구성을 통해 연구자는 정책 간 차이, 희소 보상(Sparse Reward), 궤적 길이, 중요도 가중치가 학습 성능(Learning Performance)에 어떠한 영향을 미치는지 분석할 수 있다.

실험적 비교(Experimental Comparison)에서는 일관된 환경 구성(Environment Configuration), 할인 계수(Discount Factor), 초기화 절차(Initialization Procedure), 상호작용 예산(Interaction Budget)을 유지해야 한다. 동적 계획법(Dynamic Programming)을 통해 획득한 기준 가치(Reference Value)는 추정 정확도(Estimation Accuracy)의 정량적 평가(Quantitative Evaluation)를 지원할 수 있다. 평균 반환값(Average Return), 성공률(Success Rate), 가치 추정의 평균 제곱근 오차(Root Mean Squared Value Error), 중요도 가중치 분포(Importance-Weight Distribution), 유효 표본 크기(Effective Sample Size)는 성능과 통계적 안정성(Statistical Stability)을 평가하기 위한 상호 보완적인 측정 지표를 제공한다.

온 정책 몬테카를로 방법은 개념적 단순성(Conceptual Simplicity)과 경험 수집 및 정책 평가 사이의 직접적인 일관성(Consistency)을 제공하는 반면, 오프 정책 방법은 탐험과 최적화를 분리하는 데 더 높은 유연성(Flexibility)을 제공한다. 어느 한 접근법이 항상 더 높은 표본 효율성(Sample Efficiency)이나 신뢰성(Reliability)을 제공하는 것은 아니다. 상대적인 효과는 정책 유사성(Policy Similarity), 상태-행동 포괄 범위(State-Action Coverage), 궤적 길이, 반환값 분산(Return Variance)에 따라 달라지며, 이러한 개념은 SARSA, 큐 러닝(Q-Learning), 이후의 시간차 학습 방법(Temporal Difference Methods)을 이해하기 위한 필수적인 기반을 형성한다.

## 04.04 Variance and Sample Efficiency

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Variance and sample efficiency are fundamental considerations in Monte Carlo reinforcement learning because value estimates are derived from finite collections of sampled episodes. Although Monte Carlo methods can estimate expected returns without an explicit environment model, individual observations may differ substantially from their expected values. Understanding this variability is essential for reliable policy evaluation and control.

Variance describes the degree to which observed returns fluctuate around their expected value. Even when an agent repeatedly starts from the same state and follows an identical policy, different trajectories may produce different cumulative rewards. These variations arise from stochastic state transitions, probabilistic action selection, reward uncertainty, and differences in episode duration.

Monte Carlo methods use complete episode returns as learning targets, making their estimates sensitive to uncertainty accumulated throughout a trajectory. A single action may influence numerous subsequent transitions and rewards before termination. As the number of uncertain events increases, the variability of observed returns can become substantial, particularly in environments involving long decision horizons.

Sample efficiency measures how effectively a learning algorithm converts collected experience into accurate value estimates or improved policies. A sample-efficient algorithm achieves a specified performance level using relatively few environmental interactions. This property becomes particularly important when experience collection requires expensive computation, physical equipment, human supervision, or considerable execution time.

The relationship between variance and sample efficiency can be understood through statistical estimation. For independent observations with finite variance, the variance of the sample mean decreases in proportion to the inverse of the sample count. Consequently, reducing the standard error by half generally requires four times as many observations, demonstrating why high-variance returns can substantially increase learning costs.

The discount factor influences return variance by determining the contribution of future rewards. A smaller discount factor reduces the influence of distant and potentially uncertain outcomes, often improving estimation stability. However, excessive discounting can prevent the agent from recognizing important long-term consequences. Discount factor selection must therefore reflect the actual decision-making objective.

Sparse rewards introduce additional challenges because most sampled episodes may provide little useful information about successful behavior. In navigation environments, an agent may receive a positive reward only after reaching its destination. Until successful trajectories are discovered, many state-action pairs may retain indistinguishable value estimates, making meaningful policy improvement difficult despite extensive interaction.

Exploration strategies directly influence sample efficiency by determining which states and actions are visited. Insufficient exploration prevents the discovery of potentially valuable decisions, while excessive exploration can generate large quantities of unproductive experience. An appropriately designed exploration schedule improves experience coverage while gradually concentrating interactions on promising behavioral strategies.

First-visit and every-visit Monte Carlo methods exhibit different statistical characteristics. First-visit estimation uses one observation per visited state or state-action pair within an episode, whereas every-visit estimation incorporates repeated occurrences. Although every-visit methods collect more observations, correlations between returns mean that additional updates do not necessarily provide proportionally more independent information.

Incremental averaging improves computational and memory efficiency by updating value estimates without storing all historical returns. However, reducing storage requirements does not automatically improve statistical sample efficiency. Learning systems must distinguish between computational efficiency, memory efficiency, and the number of environmental interactions required to achieve reliable estimates.

Off-policy Monte Carlo methods introduce additional variance through importance sampling. When the behavior policy differs substantially from the target policy, trajectory probability ratios can become extremely large or small. A limited number of highly weighted episodes may dominate the estimated value function, reducing the effective amount of information available from an otherwise extensive experience collection.

Weighted importance sampling and per-decision importance sampling provide mechanisms for improving estimation stability. Weight normalization limits the relative influence of extreme observations, while per-decision weighting avoids applying unnecessary probability ratios to individual rewards. Importance-weight clipping can further reduce variance, although introducing such restrictions generally creates statistical bias.

The bias-variance trade-off explains an important difference between Monte Carlo and Temporal Difference learning. Complete Monte Carlo returns provide unbiased targets for fixed-policy evaluation under appropriate conditions but may exhibit high variance. Temporal Difference methods use bootstrapped estimates that can introduce bias while often reducing variance and enabling learning before episode termination.

The FrozenLake benchmark provides a controlled environment for investigating variance and sample efficiency. Deterministic 4x4 and 8x8 configurations allow researchers to isolate variability caused by exploratory action selection and trajectory structure. Comparing different exploration probabilities, discount factors, and episode budgets reveals how environmental complexity and learning parameters influence estimation stability.

Experimental evaluation should measure learning performance against the total number of environmental transitions rather than relying exclusively on episode counts. Average return, success rate, return variance, value estimation error, and interactions required to reach a predefined performance threshold provide complementary measurements. Multiple independent random seeds help establish statistically meaningful comparisons.

Reference solutions obtained through Dynamic Programming provide a valuable baseline for evaluating Monte Carlo estimation accuracy. Prediction experiments should compare estimates with the value function of the evaluated policy, while control experiments can compare learned values and policies with optimal references. Matching discount factors, termination conditions, and environment configurations is essential for valid comparisons.

In real-world reinforcement learning, poor sample efficiency can translate directly into increased operational costs, equipment wear, energy consumption, and safety exposure. Simulation-based experience generation and carefully validated historical data can reduce dependence on physical interactions. Nevertheless, differences between simulated and operational environments must be considered when evaluating learned policies.

Variance and sample efficiency establish the practical limitations of learning exclusively from complete sampled episodes. Monte Carlo methods remain valuable because of their conceptual simplicity, model independence, and direct return estimation. However, delayed updates and potentially high variance motivate the development of Temporal Difference learning, eligibility traces, and multi-step methods that balance estimation accuracy with efficient experience utilization.

분산(Variance)과 표본 효율성(Sample Efficiency)은 유한한 수의 표본화된 에피소드(Sampled Episode)로부터 가치 추정값(Value Estimate)을 도출하는 몬테카를로 강화학습(Monte Carlo Reinforcement Learning)의 핵심적인 고려사항이다. 몬테카를로 방법(Monte Carlo Methods)은 명시적인 환경 모델(Explicit Environment Model) 없이 기대 반환값(Expected Return)을 추정할 수 있지만, 개별 관측값은 기댓값과 상당한 차이를 보일 수 있다. 이러한 변동성(Variability)을 이해하는 것은 신뢰성 있는 정책 평가(Policy Evaluation)와 제어(Control)를 수행하는 데 필수적이다.

분산은 관측된 반환값(Observed Return)이 기댓값(Expected Value)을 중심으로 얼마나 변동하는지를 나타낸다. 에이전트(Agent)가 동일한 상태에서 반복적으로 시작하고 동일한 정책(Policy)을 따르더라도 서로 다른 궤적(Trajectory)은 상이한 누적 보상(Cumulative Reward)을 생성할 수 있다. 이러한 변동은 확률적 상태 전이(Stochastic State Transition), 확률적 행동 선택(Probabilistic Action Selection), 보상 불확실성(Reward Uncertainty), 에피소드 지속 시간(Episode Duration)의 차이에서 발생한다.

몬테카를로 방법은 완전한 에피소드 반환값(Complete Episode Return)을 학습 목표값(Learning Target)으로 사용하므로, 가치 추정값은 전체 궤적에 걸쳐 누적되는 불확실성(Uncertainty)에 민감하다. 하나의 행동은 에피소드가 종료되기까지 수많은 후속 상태 전이와 보상에 영향을 미칠 수 있다. 불확실한 사건의 수가 증가함에 따라 관측된 반환값의 변동성이 상당히 커질 수 있으며, 특히 긴 의사결정 범위(Long Decision Horizon)를 가진 환경에서 이러한 특성이 두드러진다.

표본 효율성은 학습 알고리즘(Learning Algorithm)이 수집된 경험을 얼마나 효과적으로 정확한 가치 추정값이나 개선된 정책으로 변환하는지를 측정한다. 표본 효율성이 높은 알고리즘은 상대적으로 적은 환경 상호작용(Environmental Interaction)을 통해 지정된 성능 수준에 도달한다. 이러한 특성은 경험 수집(Experience Collection)에 높은 계산 비용(Computational Cost), 물리적 장비(Physical Equipment), 인간 감독(Human Supervision), 상당한 실행 시간(Execution Time)이 필요한 경우 특히 중요하다.

분산과 표본 효율성 사이의 관계는 통계적 추정(Statistical Estimation)을 통해 이해할 수 있다. 유한한 분산(Finite Variance)을 가진 독립적인 관측값(Independent Observation)의 경우, 표본 평균(Sample Mean)의 분산은 표본 수의 역수에 비례하여 감소한다. 따라서 표준 오차(Standard Error)를 절반으로 감소시키기 위해서는 일반적으로 네 배의 관측값이 필요하다. 이는 높은 분산을 가진 반환값(High-Variance Return)이 학습 비용(Learning Cost)을 상당히 증가시킬 수 있는 이유를 보여준다.

할인 계수(Discount Factor)는 미래 보상(Future Reward)의 기여도를 결정함으로써 반환값 분산(Return Variance)에 영향을 미친다. 작은 할인 계수는 시간적으로 멀리 떨어져 있으며 잠재적으로 불확실한 결과의 영향을 감소시켜 추정 안정성(Estimation Stability)을 향상시키는 경우가 많다. 그러나 과도한 할인(Excessive Discounting)은 에이전트가 중요한 장기적 결과(Long-Term Consequence)를 인식하지 못하도록 할 수 있다. 따라서 할인 계수의 선택은 실제 의사결정 목표(Decision-Making Objective)를 반영해야 한다.

희소 보상(Sparse Reward)은 대부분의 표본화된 에피소드가 성공적인 행동에 관한 유용한 정보를 거의 제공하지 못할 수 있다는 추가적인 문제를 발생시킨다. 주행 환경(Navigation Environment)에서 에이전트는 목적지에 도달한 이후에만 양의 보상(Positive Reward)을 획득할 수 있다. 성공적인 궤적(Successful Trajectory)이 발견되기 전까지 많은 상태-행동 쌍(State-Action Pair)은 서로 구별하기 어려운 가치 추정값을 유지할 수 있으며, 상당한 환경 상호작용에도 불구하고 의미 있는 정책 개선(Policy Improvement)이 어려워질 수 있다.

탐험 전략(Exploration Strategy)은 어떤 상태와 행동이 방문되는지를 결정함으로써 표본 효율성에 직접적인 영향을 미친다. 불충분한 탐험(Insufficient Exploration)은 잠재적으로 가치 있는 의사결정의 발견을 방해하는 반면, 과도한 탐험(Excessive Exploration)은 생산적이지 않은 경험을 대량으로 생성할 수 있다. 적절하게 설계된 탐험 스케줄(Exploration Schedule)은 경험 포괄 범위(Experience Coverage)를 개선하면서 유망한 행동 전략(Behavioral Strategy)에 상호작용을 점진적으로 집중시킨다.

최초 방문 몬테카를로 방법(First-Visit Monte Carlo Methods)과 모든 방문 몬테카를로 방법(Every-Visit Monte Carlo Methods)은 서로 다른 통계적 특성(Statistical Characteristic)을 나타낸다. 최초 방문 추정(First-Visit Estimation)은 하나의 에피소드에서 방문한 각 상태 또는 상태-행동 쌍에 대해 하나의 관측값을 사용하지만, 모든 방문 추정(Every-Visit Estimation)은 반복적인 방문도 반영한다. 모든 방문 방식이 더 많은 관측값을 수집하더라도 반환값 사이의 상관관계(Correlation)로 인해 추가적인 갱신이 반드시 비례적으로 더 많은 독립적인 정보를 제공하는 것은 아니다.

점진적 평균 계산(Incremental Averaging)은 모든 과거 반환값을 저장하지 않고 가치 추정값을 갱신함으로써 계산 효율성(Computational Efficiency)과 메모리 효율성(Memory Efficiency)을 향상시킨다. 그러나 저장 공간 요구사항(Storage Requirement)을 감소시키는 것이 통계적 표본 효율성(Statistical Sample Efficiency)의 향상으로 자동 연결되는 것은 아니다. 학습 시스템(Learning System)은 계산 효율성, 메모리 효율성, 신뢰성 있는 추정값을 획득하는 데 필요한 환경 상호작용 횟수를 명확하게 구분해야 한다.

오프 정책 몬테카를로 방법(Off-Policy Monte Carlo Methods)은 중요도 표본추출(Importance Sampling)을 통해 추가적인 분산을 발생시킨다. 행동 정책(Behavior Policy)이 목표 정책(Target Policy)과 상당히 다를 경우, 궤적 확률 비율(Trajectory Probability Ratio)은 극단적으로 크거나 작은 값을 가질 수 있다. 높은 가중치가 부여된 소수의 에피소드가 추정된 가치 함수(Value Function)에 지배적인 영향을 미칠 수 있으며, 이로 인해 방대한 경험을 수집하더라도 실질적으로 활용 가능한 정보량(Effective Amount of Information)이 감소할 수 있다.

가중 중요도 표본추출(Weighted Importance Sampling)과 의사결정별 중요도 표본추출(Per-Decision Importance Sampling)은 추정 안정성을 향상시키기 위한 메커니즘(Mechanism)을 제공한다. 가중치 정규화(Weight Normalization)는 극단적인 관측값의 상대적 영향을 제한하며, 의사결정별 가중치 적용(Per-Decision Weighting)은 개별 보상에 불필요한 확률 비율이 적용되는 것을 방지한다. 중요도 가중치 제한(Importance-Weight Clipping)은 분산을 더욱 감소시킬 수 있지만, 이러한 제한을 도입하면 일반적으로 통계적 편향(Statistical Bias)이 발생한다.

편향-분산 상충 관계(Bias-Variance Trade-Off)는 몬테카를로 학습과 시간차 학습(Temporal Difference Learning) 사이의 중요한 차이점을 설명한다. 완전한 몬테카를로 반환값(Monte Carlo Return)은 적절한 조건에서 고정 정책 평가(Fixed-Policy Evaluation)를 위한 비편향 목표값(Unbiased Target)을 제공하지만 높은 분산을 나타낼 수 있다. 시간차 학습 방법은 편향을 발생시킬 수 있는 부트스트래핑 기반 추정값(Bootstrapped Estimate)을 사용하지만, 일반적으로 분산을 감소시키고 에피소드가 종료되기 이전에도 학습을 수행할 수 있도록 한다.

프로즌레이크 벤치마크(FrozenLake Benchmark)는 분산과 표본 효율성을 분석하기 위한 통제된 환경(Controlled Environment)을 제공한다. 결정론적 4×4 및 8×8 환경 구성(Deterministic Environment Configuration)은 탐험적 행동 선택(Exploratory Action Selection)과 궤적 구조(Trajectory Structure)로 인해 발생하는 변동성을 분리하여 분석할 수 있도록 한다. 서로 다른 탐험 확률(Exploration Probability), 할인 계수, 에피소드 예산(Episode Budget)을 비교하면 환경 복잡성(Environmental Complexity)과 학습 매개변수(Learning Parameter)가 추정 안정성에 어떠한 영향을 미치는지 파악할 수 있다.

실험적 평가(Experimental Evaluation)에서는 에피소드 수에만 의존하지 않고 전체 환경 상태 전이(Environmental Transition) 횟수를 기준으로 학습 성능(Learning Performance)을 측정해야 한다. 평균 반환값(Average Return), 성공률(Success Rate), 반환값 분산, 가치 추정 오차(Value Estimation Error), 사전에 정의된 성능 임계값(Performance Threshold)에 도달하는 데 필요한 상호작용 횟수는 상호 보완적인 측정 지표를 제공한다. 여러 독립적인 난수 시드(Random Seed)를 사용하면 통계적으로 의미 있는 비교(Statistically Meaningful Comparison)를 수행하는 데 도움이 된다.

동적 계획법(Dynamic Programming)을 통해 획득한 기준 해(Reference Solution)는 몬테카를로 추정 정확도(Monte Carlo Estimation Accuracy)를 평가하기 위한 유용한 기준선(Baseline)을 제공한다. 예측 실험(Prediction Experiment)에서는 추정값을 평가 대상 정책의 가치 함수와 비교해야 하며, 제어 실험(Control Experiment)에서는 학습된 가치와 정책을 최적 기준값(Optimal Reference)과 비교할 수 있다. 유효한 비교를 위해서는 할인 계수, 종료 조건(Termination Condition), 환경 구성(Environment Configuration)을 동일하게 유지하는 것이 필수적이다.

실세계 강화학습(Real-World Reinforcement Learning)에서 낮은 표본 효율성은 운영 비용(Operational Cost), 장비 마모(Equipment Wear), 에너지 소비(Energy Consumption), 안전 위험 노출(Safety Exposure)의 증가로 직접 이어질 수 있다. 시뮬레이션 기반 경험 생성(Simulation-Based Experience Generation)과 신중하게 검증된 과거 데이터(Validated Historical Data)는 물리적 상호작용(Physical Interaction)에 대한 의존성을 감소시킬 수 있다. 그럼에도 불구하고 학습된 정책을 평가할 때에는 시뮬레이션 환경(Simulated Environment)과 실제 운영 환경(Operational Environment) 사이의 차이를 고려해야 한다.

분산과 표본 효율성은 완전하게 표본화된 에피소드에만 의존하는 학습 방식의 실질적인 한계(Practical Limitation)를 보여준다. 몬테카를로 방법은 개념적 단순성(Conceptual Simplicity), 모델 독립성(Model Independence), 직접적인 반환값 추정(Direct Return Estimation)이라는 특성으로 인해 여전히 중요한 가치를 가진다. 그러나 지연된 갱신(Delayed Update)과 잠재적으로 높은 분산은 추정 정확도와 효율적인 경험 활용(Experience Utilization) 사이의 균형을 유지하기 위한 시간차 학습, 적격성 추적(Eligibility Trace), 다단계 학습 방법(Multi-Step Method)의 발전을 촉진하는 중요한 배경이 된다.
