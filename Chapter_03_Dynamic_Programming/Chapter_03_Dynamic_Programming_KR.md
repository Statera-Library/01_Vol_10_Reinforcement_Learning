**Volume 10. Reinforcement Learning**

# 03. Dynamic Programming

## 03.00 Model Based Planning Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

모델 기반 계획(Model-Based Planning)은 에이전트(Agent)가 환경의 명시적인 모델(Explicit Model)을 활용하여 적절한 행동을 결정하는 강화학습(Reinforcement Learning)의 핵심 접근 방식이다. 에이전트는 직접적인 환경 상호작용과 축적된 경험에만 의존하는 대신, 가능한 의사결정의 결과를 예측하고 장기적인 성과를 평가한다. 이러한 능력은 실제 환경에서 행동을 실행하기 전에 체계적인 의사결정(Decision-Making)을 수행할 수 있도록 한다.

모델 기반 계획의 수학적 기반은 마르코프 결정 과정(Markov Decision Process, MDP)이며, 이는 상태(State), 행동(Action), 전이 확률(Transition Probability), 보상 함수(Reward Function), 할인율(Discount Factor)을 통해 환경을 표현한다. 이러한 구성 요소가 알려져 있으면 에이전트는 다양한 행동에 따른 기대 결과를 계산할 수 있다. 따라서 환경 모델(Environment Model)은 순차적 의사결정(Sequential Decision-Making)을 구조화된 수학적 최적화 문제(Mathematical Optimization Problem)로 변환하는 데 필요한 정보를 제공한다.

환경 모델은 일반적으로 전이 동역학(Transition Dynamics)과 보상 생성(Reward Generation)이라는 두 가지 핵심 특성을 설명한다. 전이 동역학은 현재 상태에서 특정 행동을 실행한 이후 특정한 다음 상태에 도달할 확률을 정의한다. 보상 생성은 해당 상태 전이와 관련된 즉각적인 이익 또는 비용을 설명한다. 이러한 구성 요소를 결합하면 에이전트는 물리적 환경(Physical Environment)에서 행동을 반복적으로 실행하지 않고도 가상 상호작용(Hypothetical Interaction)을 평가할 수 있다.

동적 계획법(Dynamic Programming, DP)은 완전한 환경 모델을 사용할 수 있을 때 순차적 의사결정 문제를 해결하기 위한 수학적 알고리즘의 집합을 제공한다. 기본 원리는 복잡한 최적화 문제를 서로 연결된 작은 하위 문제(Subproblem)로 분해하는 것이다. 이러한 하위 문제를 해결하고 그 결과를 재사용함으로써 동적 계획법은 가능한 모든 행동 시퀀스(Action Sequence)를 전수 탐색(Exhaustive Enumeration)할 때 발생하는 중복 계산을 방지한다.

벨만 방정식(Bellman Equation)은 현재 상태의 가치와 후속 상태(Successor State)의 기대 가치 사이에 존재하는 재귀적 관계(Recursive Relationship)를 정의한다. 에이전트는 가능한 모든 의사결정에 대해 미래 보상의 전체 시퀀스를 독립적으로 계산하는 대신, 즉각적인 보상(Immediate Reward)과 할인된 미래 가치(Discounted Future Value)를 결합한다. 이러한 재귀적 구조는 바람직한 결과와 바람직하지 않은 결과에 관한 정보가 전체 상태 공간(State Space)에 걸쳐 전파될 수 있도록 한다.

모델 기반 계획에서는 예측(Prediction)과 제어(Control)를 구분한다. 예측은 에이전트가 특정 정책(Policy)을 따를 때 획득하는 기대 누적 보상(Expected Cumulative Reward)을 결정하는 과정이며, 제어는 기대 누적 보상을 최대화하는 정책을 탐색하는 과정이다. 동적 계획법은 정책 평가(Policy Evaluation)와 정책 개선(Policy Improvement)을 통해 이러한 두 가지 목표를 해결하며, 최적의 의사결정 전략(Optimal Decision-Making Strategy)을 발견하기 위한 체계적인 기반을 제공한다.

정책 평가(Policy Evaluation)는 고정된 정책과 관련된 상태 가치 함수(State-Value Function)를 추정하는 과정이다. 전이 확률, 보상 함수 및 행동 선택 확률(Action-Selection Probability)이 주어지면 알고리즘은 벨만 기대 방정식(Bellman Expectation Equation)을 사용하여 상태 가치를 반복적으로 갱신한다. 적절한 수렴 조건(Convergence Condition)에서 이러한 반복 계산은 해당 정책의 실제 기대 반환값(Expected Return)에 접근하며, 환경 내 다양한 상태의 상대적인 바람직성을 나타낸다.

정책 개선(Policy Improvement)은 평가된 상태 가치 함수를 활용하여 더 나은 기대 결과를 제공하는 행동을 식별한다. 에이전트는 각 상태에서 선택 가능한 행동과 관련된 즉각적인 보상 및 후속 상태의 할인된 가치를 비교한다. 이러한 기대값을 최대화하는 행동을 선택하면 탐욕적 정책(Greedy Policy)이 생성되며, 정책 개선의 표준 가정(Standard Assumption)하에서 새로운 정책은 이전에 평가된 정책과 같거나 더 우수한 성능을 제공한다.

정책 반복법(Policy Iteration)은 정책 평가와 정책 개선을 반복적인 최적화 과정(Iterative Optimization Process)으로 통합한다. 알고리즘은 임의의 정책(Arbitrary Policy)에서 시작하여 해당 정책의 가치 함수(Value Function)를 추정하고, 이후 개선된 정책을 구성한다. 이러한 연산은 정책이 안정화될 때까지 반복된다. 유한 할인 마르코프 결정 과정(Finite Discounted Markov Decision Process)에서 정확한 정책 반복법(Exact Policy Iteration)은 유한한 횟수의 정책 개선 단계를 거쳐 최적 정책(Optimal Policy)으로 수렴한다.

가치 반복법(Value Iteration)은 가치 추정(Value Estimation)과 탐욕적 행동 선택(Greedy Action Selection)을 하나의 갱신 연산(Update Operation)으로 결합하는 대안적인 접근 방식이다. 중간 정책을 완전히 평가하는 대신, 알고리즘은 벨만 최적 방정식(Bellman Optimality Equation)을 반복적으로 적용하여 상태 가치를 개선한다. 가치 함수가 충분히 수렴하면 가장 높은 기대 반환값을 제공하는 행동을 선택함으로써 최적 정책 또는 근사 최적 정책(Approximately Optimal Policy)을 추출할 수 있다.

할인율(Discount Factor)은 동적 계획법의 계획 범위(Planning Horizon)와 수렴 특성(Convergence Property)을 결정하는 데 중요한 역할을 한다. 작은 할인율은 즉각적인 보상을 강조하는 반면, 큰 할인율은 먼 미래에 발생하는 결과의 영향력을 증가시킨다. 할인율이 1보다 작은 유한 마르코프 결정 과정에서 벨만 최적 연산자(Bellman Optimality Operator)는 축약 사상(Contraction Mapping)의 특성을 가지며, 유일한 최적 가치 함수(Optimal Value Function)로 수렴한다는 수학적 보장을 제공한다.

프로즌레이크 환경(FrozenLake Environment)은 모델 기반 계획을 이해하기 위한 실용적인 벤치마크(Benchmark)를 제공한다. 이산 격자 구조(Discrete Grid Structure)는 시작 위치, 얼어붙은 표면, 구멍 및 목표 상태(Goal State)로 구성된다. 결정론적 상태 전이(Deterministic Transition)로 설정하면 학습자는 보상이 격자 전체에 어떻게 전파되는지 확인할 수 있으며, 동적 계획법이 반복적인 탐색 에피소드(Exploratory Episode) 없이 효과적인 경로 탐색 정책(Navigation Policy)을 발견하는 과정을 분석할 수 있다.

4×4 및 8×8 크기의 결정론적 프로즌레이크 환경을 비교하면 상태 공간 복잡도(State-Space Complexity)와 계산 요구사항(Computational Requirement) 사이의 관계를 이해할 수 있다. 더 큰 환경은 더 많은 상태와 잠재적으로 더 긴 의사결정 시퀀스를 포함하므로 가치 전파(Value Propagation)에 필요한 계산량이 증가한다. 또한 도출된 최적 가치 함수는 몬테카를로 방법(Monte Carlo Methods)과 시간차 학습(Temporal Difference Learning) 알고리즘의 정확도를 평가하기 위한 유용한 기준 해(Reference Solution)를 제공한다.

수학적 장점에도 불구하고 정확한 동적 계획법(Exact Dynamic Programming)은 상당한 실용적 한계에 직면한다. 완전한 환경 모델을 확보하지 못하거나, 모델이 부정확하거나, 모델 구축에 높은 계산 비용이 발생할 수 있다. 또한 고차원 상태 공간(High-Dimensional State Space)이나 연속 상태 공간(Continuous State Space)을 가진 환경은 일반적으로 관리 가능한 크기의 전이 테이블(Transition Table)로 표현하기 어렵다. 이러한 한계는 가능한 모든 상태 전이를 열거하는 대신 관측된 상호작용을 통해 기대 반환값을 추정하는 샘플링 기반 방법(Sampling-Based Methods)의 필요성을 제시한다.

따라서 모델 기반 계획은 강화학습의 이론적 기반(Theoretical Foundation)과 공학적 기준(Engineering Reference)을 동시에 확립한다. 정책 평가, 정책 반복법 및 가치 반복법은 알려진 환경 동역학(Environment Dynamics)으로부터 최적 행동(Optimal Behavior)을 도출하는 방법을 보여준다. 이러한 방법의 계산적 한계는 점차 복잡해지는 환경을 처리하기 위한 몬테카를로 방법, 시간차 학습, 함수 근사(Function Approximation), 그리고 계획 및 학습 통합 아키텍처(Integrated Planning and Learning Architecture)가 발전하게 된 배경을 설명한다.

## 03.01 Policy Evaluation [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

정책 평가(Policy Evaluation)는 마르코프 결정 과정(Markov Decision Process, MDP)에서 특정 정책의 기대 장기 성능(Expected Long-Term Performance)을 결정하는 강화학습(Reinforcement Learning)의 기본적인 예측 과정이다. 더 나은 행동을 발견하려는 정책 최적화(Policy Optimization)와 달리, 정책 평가는 기존 정책을 따를 때 발생하는 결과를 이해하는 데 집중한다. 이는 이후의 정책 개선(Policy Improvement)과 최적 제어(Optimal Control)를 위한 수학적 기반을 확립한다.

정책(Policy)은 특정 상태에서 선택 가능한 각 행동을 선택할 확률을 정의한다. 결정론적 정책(Deterministic Policy)은 각 상태에 하나의 행동을 할당하는 반면, 확률적 정책(Stochastic Policy)은 선택 가능한 행동에 대한 확률 분포(Probability Distribution)를 정의한다. 정책 평가는 지정된 정책과 관련된 행동 선택 확률(Action-Selection Probability) 및 환경 전이 동역학(Environmental Transition Dynamics)에 따라 기대 반환값을 계산함으로써 두 가지 표현 방식을 모두 지원한다.

정책 평가의 주요 목표는 일반적으로 Vπ(s)로 표현되는 상태 가치 함수(State-Value Function)를 계산하는 것이다. 이 함수는 에이전트(Agent)가 상태 s에서 시작하여 이후 정책 π를 따를 때 획득하는 기대 누적 할인 보상(Expected Cumulative Discounted Reward)을 나타낸다. 높은 상태 가치(State Value)는 더 바람직한 장기적 기대 결과를 의미하며, 낮은 가치는 동일한 정책과 환경 조건에서 상대적으로 바람직하지 않은 결과를 나타낸다.

Qπ(s,a)로 표현되는 행동 가치 함수(Action-Value Function)는 상태 s에서 행동 a를 실행한 이후 정책 π를 따를 때 획득하는 기대 반환값(Expected Return)을 추정함으로써 상호 보완적인 관점을 제공한다. 상태 가치 함수가 주어진 정책에서 특정 상태의 전반적인 바람직성을 평가하는 반면, 행동 가치 함수는 개별 의사결정의 가치를 구분한다. 이러한 차이는 이후의 정책 개선(Policy Improvement) 과정에서 특히 중요하다.

벨만 기대 방정식(Bellman Expectation Equation)은 정책 평가를 위한 재귀적 수학 기반(Recursive Mathematical Foundation)을 제공한다. 이 방정식은 상태의 가치를 기대 즉각적 보상(Expected Immediate Reward)과 가능한 후속 상태(Successor State)의 할인된 가치의 합으로 표현한다. 이러한 기대값은 정책에 따른 행동 선택 확률과 환경의 상태 전이 확률(Transition Probability)을 모두 반영하여 서로 연결된 상태 가치 사이의 일관된 관계를 확립한다.

완전한 환경 모델(Environment Model)을 사용할 수 있는 경우, 정책 평가는 샘플링된 궤적(Sampled Trajectory)을 수집하지 않고도 기대값을 직접 계산할 수 있다. 전이 확률과 보상 정보는 환경 모델에서 획득되며, 가능한 모든 결과가 각각의 발생 확률에 따라 계산에 반영된다. 이러한 전체 기대값 접근 방식(Full-Expectation Approach)은 동적 계획법(Dynamic Programming)을 샘플링된 경험에 의존하는 몬테카를로 방법(Monte Carlo Methods) 및 시간차 학습(Temporal Difference Learning)과 구분한다.

WG-RL-01 구현 구조(Implementation Structure)에서 알고리즘 D15로 지정된 반복적 정책 평가(Iterative Policy Evaluation)는 벨만 기대 방정식을 반복적으로 적용하여 가치 함수를 추정한다. 알고리즘은 일반적으로 비종료 상태(Nonterminal State)의 가치를 0 또는 다른 유계 추정값(Bounded Estimate)으로 초기화한다. 이후 즉각적인 보상과 후속 상태의 할인된 가치를 결합하여 추정값이 충분히 안정화될 때까지 각 상태의 가치를 반복적으로 갱신한다.

상태 공간(State Space) 전체를 한 번 순회하는 과정을 스위프(Sweep)라고 한다. 스위프 과정에서 알고리즘은 모든 비종료 상태에 대해 선택 가능한 행동과 발생 가능한 상태 전이를 평가한다. 보상에 관한 정보는 직접적으로 연결된 상태에서 더 멀리 떨어진 상태로 점진적으로 전파된다. 따라서 반복적인 스위프를 통해 가치 함수는 지정된 정책을 따를 때 발생하는 점점 더 장기적인 결과를 표현할 수 있게 된다.

동기식 정책 평가(Synchronous Policy Evaluation)는 이전 반복 단계의 추정값을 사용하여 갱신된 모든 상태 가치를 계산한다. 이러한 접근 방식은 이전 가치와 갱신된 가치를 별도로 유지함으로써 각 스위프에 대한 명확한 수학적 해석을 제공한다. 비동기식 평가(Asynchronous Evaluation) 또는 제자리 평가(In-Place Evaluation)는 새롭게 계산된 가치를 후속 갱신에 즉시 반영하여 추가적인 메모리 요구량을 줄이면서 정보 전파(Information Propagation)를 가속할 수 있다.

할인율(Discount Factor)은 평가된 상태 가치에 미래 보상이 기여하는 정도를 제어한다. 할인율이 0에 가까워지면 즉각적인 보상이 평가를 지배한다. 더 큰 할인율은 장기적인 결과의 중요성을 증가시키지만, 수렴에 도달하기 위해 더 많은 반복 계산이 필요할 수 있다. 유한 할인 마르코프 결정 과정(Finite Discounted MDP)에서 할인율이 엄격하게 1보다 작은 경우, 벨만 기대 연산자(Bellman Expectation Operator)는 축약 사상(Contraction Mapping)의 특성을 가진다.

수렴(Convergence)은 일반적으로 연속적인 반복 단계에서 계산된 상태 가치 추정값 사이의 최대 절대 차이(Maximum Absolute Difference)를 측정하여 판단한다. 이러한 차이가 사전에 정의된 허용 오차(Tolerance)보다 작아지면 반복 평가 과정이 종료된다. 작은 허용 오차는 일반적으로 더 정확한 추정값을 제공하지만 계산 요구량을 증가시킨다. 과도한 계산을 방지하고 예상하지 못한 수렴 문제를 식별하기 위해 최대 반복 횟수(Maximum Iteration Limit)를 설정할 수도 있다.

프로즌레이크 환경(FrozenLake Environment)은 반복적 정책 평가를 구현하기 위한 실용적인 벤치마크(Benchmark)를 제공한다. 이산 상태(Discrete State), 선택 가능한 이동 행동(Movement Action), 종료 조건(Terminal Condition), 접근 가능한 전이 모델(Transition Model)은 이 환경을 고전적 동적 계획법(Classical Dynamic Programming)에 적합하게 만든다. is_slippery=False를 사용하는 결정론적 설정(Deterministic Configuration)은 고정된 정책이 격자 전체의 경로 탐색 결과와 보상 전파(Reward Propagation)에 미치는 영향을 분석하기 쉽게 한다.

짐나지움(Gymnasium)에서 프로즌레이크의 전이 모델은 래퍼가 제거된 환경(Unwrapped Environment)의 P 속성(Attribute)을 통해 접근할 수 있다. 각 상태-행동 항목(State-Action Entry)은 전이 확률, 후속 상태, 보상 및 종료 지시자(Termination Indicator)를 포함하여 가능한 상태 전이를 설명한다. 정책 평가 과정에서 종료 전이(Terminal Transition)에는 후속 상태의 할인된 가치를 포함해서는 안 된다. 올바른 종료 상태 처리(Terminal-State Handling)는 잘못된 보상 전파와 부정확한 가치 추정을 방지한다.

4×4 및 8×8 격자 구조(Grid Configuration)의 프로즌레이크 환경을 비교하면 상태 공간 복잡도(State-Space Complexity)의 증가가 평가 성능에 미치는 영향을 확인할 수 있다. 유용한 실험 측정 지표(Experimental Metric)에는 스위프 횟수, 실행 시간(Execution Time), 최대 가치 변화량(Maximum Value Change), 벨만 잔차(Bellman Residual), 최종 상태 가치 추정값 등이 포함된다. 의미 있는 비교를 위해 정책, 할인율, 초기화 전략(Initialization Strategy) 및 수렴 허용 오차(Convergence Tolerance)는 일관되게 유지해야 한다.

전체 평가 스위프의 계산 복잡도(Computational Complexity)는 상태의 수, 선택 가능한 행동의 수, 가능한 후속 상태의 수에 따라 결정된다. 밀집 전이 모델(Dense Transition Model)의 경우 최악의 계산 복잡도(Worst-Case Computational Complexity)는 행동의 수에 상태 수의 제곱을 곱한 값에 비례한다. 희소 전이 표현(Sparse Transition Representation)은 전이 확률이 0이 아닌 상태 전이만 처리함으로써 불필요한 계산을 감소시킨다.

정책 평가는 벨만 기대 방정식으로부터 도출된 연립 선형 방정식(System of Linear Equations)을 해결하는 방식으로도 수행할 수 있다. 직접 해법(Direct Solution)은 상대적으로 작은 유한 환경에서 실용적이지만, 상태 공간의 크기가 증가함에 따라 계산 및 메모리 요구량도 증가한다. 반복적 방법(Iterative Method)은 점진적 계산(Incremental Computation), 유연한 갱신 스케줄링(Update Scheduling), 희소 환경 동역학(Sparse Environmental Dynamics)의 효율적인 활용을 지원하는 대안적인 접근 방식을 제공한다.

궁극적으로 정책 평가는 정책 반복법(Policy Iteration)에 필요한 예측 메커니즘(Prediction Mechanism)을 제공하고 샘플링 기반 강화학습(Sampling-Based Reinforcement Learning)을 이해하기 위한 기준을 확립한다. 정확한 정책 평가는 후속 알고리즘이 정책의 품질(Policy Quality)과 추정 오차(Estimation Error)를 구분할 수 있도록 한다. 대규모 환경이나 알려지지 않은 환경에서는 정확한 모델 기반 평가(Exact Model-Based Evaluation)가 비실용적이지만, 그 수학적 원리는 몬테카를로 예측(Monte Carlo Prediction), 시간차 학습 및 현대적인 가치 기반 강화학습(Value-Based Reinforcement Learning)의 핵심 기반으로 유지된다.

## 03.02 Policy Iteration [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

정책 반복법(Policy Iteration)은 정책 평가(Policy Evaluation)와 정책 개선(Policy Improvement)을 반복적으로 교대 수행하여 마르코프 결정 과정(Markov Decision Process, MDP)에서 최적 정책(Optimal Policy)을 발견하는 기본적인 동적 계획법(Dynamic Programming) 알고리즘이다. 완전한 환경 모델(Environment Model)을 사용할 수 있는 경우, 알고리즘은 기존 의사결정 전략을 체계적으로 평가하고 더 나은 대안으로 대체함으로써 순차적 의사결정 최적화(Sequential Decision Optimization)를 위한 수학적 기반의 접근 방식을 확립한다.

정책 반복법의 핵심 원리는 정확하게 평가된 정책이 개선된 행동을 식별하는 데 충분한 정보를 제공한다는 것이다. 알고리즘은 가능한 모든 정책을 전수 탐색(Exhaustive Search)하는 대신 상태 가치(State Value)와 행동 결과(Action Outcome) 사이의 관계를 활용한다. 이러한 접근 방식은 잠재적으로 매우 방대한 정책 탐색 문제(Policy Search Problem)를 가치 추정(Value Estimation)과 탐욕적 의사결정(Greedy Decision-Making) 연산으로 구성된 체계적인 과정으로 변환한다.

정책 반복법은 선택 가능한 상태와 행동에 대해 임의의 정책(Arbitrary Policy)을 초기화하는 것으로 시작한다. 초기 정책(Initial Policy)은 행동을 무작위로 선택하거나, 선택 가능한 행동에 동일한 확률을 할당하거나, 사전에 정의된 결정론적 전략(Deterministic Strategy)을 따를 수 있다. 초기화(Initialization)는 계산 효율성(Computational Efficiency)에 영향을 미칠 수 있지만, 표준적인 유한 할인 마르코프 결정 과정(Finite Discounted MDP)의 가정하에서 정확한 정책 반복법(Exact Policy Iteration)은 초기 정책과 관계없이 궁극적으로 최적 정책을 발견한다.

정책 평가 단계(Policy Evaluation Phase)는 현재 정책과 관련된 상태 가치 함수(State-Value Function) Vπ(s)를 계산한다. 알고리즘은 벨만 기대 방정식(Bellman Expectation Equation)을 사용하여 지정된 정책을 따를 때 각 상태에서 획득하는 기대 누적 할인 보상(Expected Cumulative Discounted Reward)을 결정한다. 이러한 계산에는 행동 선택 확률(Action-Selection Probability), 환경 전이 확률(Environmental Transition Probability), 즉각적인 보상(Immediate Reward), 후속 상태(Successor State)의 할인된 가치가 반영된다.

앞선 절에서 알고리즘 D15로 소개된 반복적 정책 평가(Iterative Policy Evaluation)는 현재 정책의 가치 함수를 추정하기 위한 실용적인 메커니즘(Mechanism)을 제공한다. 상태 가치는 연속적인 추정값 사이의 최대 차이가 사전에 정의된 수렴 허용 오차(Convergence Tolerance)보다 작아질 때까지 반복적으로 갱신된다. 도출된 가치 함수는 대안적인 행동이 더 나은 기대 결과를 제공하는지 판단하는 데 필요한 정량적 정보(Quantitative Information)를 제공한다.

정책 개선 단계(Policy Improvement Phase)는 평가된 가치 함수를 사용하여 각 비종료 상태(Nonterminal State)에서 선택 가능한 모든 행동을 검토한다. 알고리즘은 각 행동에 대해 가능한 모든 상태 전이를 고려하여 기대 즉각적 보상(Expected Immediate Reward)과 할인된 후속 상태 가치(Discounted Successor-State Value)를 계산한다. 이러한 기대값을 최대화하는 행동을 선택함으로써 현재 가치 함수와 알려진 환경 동역학(Environmental Dynamics)에 대한 탐욕적 정책(Greedy Policy)을 생성한다.

정책 개선 정리(Policy Improvement Theorem)는 기존 정책을 탐욕적 대안(Greedy Alternative)으로 대체하기 위한 수학적 정당성을 확립한다. 모든 상태에서 개선된 의사결정에 따른 기대 행동 가치(Expected Action Value)가 현재 상태 가치보다 크거나 같다면, 새롭게 도출된 정책은 기존 정책과 같거나 더 우수한 성능을 제공한다. 정확한 평가(Exact Evaluation) 조건에서 이러한 관계는 연속적인 정책 개선이 기대 반환값(Expected Return)을 감소시키지 않는다는 것을 보장한다.

정책 평가와 정책 개선은 일반화된 정책 반복법(Generalized Policy Iteration, GPI)이라고 불리는 반복적인 최적화 주기(Optimization Cycle)를 형성한다. 정책 평가는 가치 함수가 현재 정책과 일관성을 갖도록 하며, 정책 개선은 정책이 가치 함수에 대해 탐욕적인 특성을 갖도록 한다. 이러한 연산은 서로 다른 즉각적인 목표를 추구하지만, 두 연산의 상호작용을 통해 정책과 가치 함수는 점진적으로 상호 일관성(Mutual Consistency)과 최적성(Optimality)에 접근한다.

정책 안정성(Policy Stability)은 고전적 정책 반복법(Classical Policy Iteration)의 주요 종료 조건(Termination Condition)을 제공한다. 각 정책 개선 단계 이후 알고리즘은 새롭게 선택된 행동과 이전 정책의 행동을 비교한다. 정확한 평가와 탐욕적 개선 이후 관련된 모든 상태에서 행동의 변화가 발생하지 않으면 해당 정책은 벨만 최적 조건(Bellman Optimality Condition)을 충족한다. 일관된 동률 처리(Consistent Tie-Breaking)는 동일한 가치를 가진 행동 사이에서 불필요한 전환이 발생하는 것을 방지한다.

유계 보상(Bounded Reward)과 1보다 작은 할인율(Discount Factor)을 갖는 유한 마르코프 결정 과정(Finite MDP)에서 정확한 정책 반복법은 동률이 일관되게 처리될 경우 유한한 횟수의 정책 개선 단계를 거쳐 최적 정책으로 수렴한다. 이러한 특성은 결정론적 정책(Deterministic Policy)의 개수가 유한하다는 사실과 가치 함수의 단조 개선(Monotonic Improvement)으로부터 도출된다. 그러나 정책 개선 단계의 횟수와 평가 스위프(Evaluation Sweep)의 횟수는 환경의 특성에 따라 달라진다.

WG-RL-01 구현 구조(Implementation Structure)에서 알고리즘 D01로 지정된 정책 반복법은 결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)을 사용하여 시연할 수 있다. 전이 모델(Transition Model)은 짐나지움(Gymnasium)의 래퍼가 제거된 환경(Unwrapped Environment)의 P 속성을 통해 접근할 수 있으며, 전이 확률, 후속 상태, 보상 및 종료 지시자(Termination Indicator)를 제공한다. 이러한 표현 방식은 탐색적 상호작용 에피소드(Exploratory Interaction Episode) 없이 기대 결과를 직접 계산할 수 있도록 지원한다.

프로즌레이크(FrozenLake)에서 정책 반복법은 목표에 도달하는 것과 관련된 기대 할인 보상(Expected Discounted Reward)을 최대화하는 경로 탐색 의사결정(Navigation Decision)을 점진적으로 발견한다. 정책 평가 과정에서 보상 정보는 현재 정책에 따라 상태 전체에 전파된다. 정책 개선 과정에서 알고리즘은 더 높은 가치를 가진 상태로 이동하는 행동을 식별한다. 수학적으로 일관된 갱신을 보장하기 위해 종료 전이(Terminal Transition)에서는 미래 가치의 기여분을 제외해야 한다.

4×4 및 8×8 격자 구조(Grid Configuration)의 결정론적 프로즌레이크 환경을 비교하면 상태 공간 복잡도(State-Space Complexity)가 정책 반복법에 미치는 영향을 확인할 수 있다. 관련 실험 측정 지표(Experimental Metric)에는 정책 개선 주기의 횟수, 전체 평가 스위프 횟수, 실행 시간(Execution Time), 벨만 잔차(Bellman Residual), 최종 정책 성능(Final Policy Performance)이 포함된다. 일관된 할인율, 수렴 허용 오차 및 초기화 전략(Initialization Strategy)은 서로 다른 환경 설정 간의 재현 가능한 비교(Reproducible Comparison)를 지원한다.

정책 반복법의 계산 비용(Computational Cost)은 정책 평가 단계의 영향을 크게 받는다. 밀집 전이 모델(Dense Transition Model)의 경우 전체 평가 스위프는 행동의 수에 상태 수의 제곱을 곱한 값에 비례하는 연산을 요구할 수 있다. 따라서 대규모 환경에서는 반복적인 평가 스위프의 계산 비용이 증가할 수 있지만, 희소 전이 표현(Sparse Transition Representation)과 효율적인 수치해석 방법(Numerical Method)을 활용하면 계산 요구량(Computational Requirement)을 상당히 줄일 수 있다.

수정된 정책 반복법(Modified Policy Iteration)은 각 정책 개선 단계 이전에 제한된 횟수의 평가 스위프를 수행함으로써 이러한 계산적 한계를 해결한다. 모든 중간 가치 함수(Intermediate Value Function)가 완전히 수렴하도록 요구하는 대신, 평가 정확도(Evaluation Accuracy)와 최적화 빈도(Optimization Frequency) 사이의 균형을 유지한다. 이러한 접근 방식은 고전적 정책 반복법과 탐욕적 최적화(Greedy Optimization)를 가치 갱신(Value Update)에 직접 통합하는 가치 반복법(Value Iteration) 사이의 개념적 연결을 확립한다.

정책 반복법의 실용적 한계는 주로 명시적인 환경 모델(Explicit Environment Model)에 대한 의존성과 상태 공간을 반복적으로 처리해야 한다는 특성에서 발생한다. 연속적 환경(Continuous Environment), 고차원 환경(High-Dimensional Environment) 또는 알려지지 않은 환경(Unknown Environment)에서는 정확한 전이 기대값(Transition Expectation)을 확보하지 못하거나 계산 비용이 지나치게 높을 수 있다. 이러한 한계는 정책 최적화를 고전적인 테이블 기반 표현(Tabular Representation) 이상으로 확장하기 위한 근사 정책 평가(Approximate Policy Evaluation), 샘플링 기반 학습(Sampling-Based Learning), 함수 근사(Function Approximation) 기술의 필요성을 제시한다.

궁극적으로 정책 반복법은 강화학습(Reinforcement Learning)에서 예측(Prediction)과 제어(Control)가 어떻게 상호작용하는지 이해하기 위한 엄밀한 기반을 제공한다. 정책 반복법을 통해 도출된 최적 가치 함수(Optimal Value Function)와 최적 정책은 가치 반복법, 몬테카를로 제어(Monte Carlo Control), 시간차 학습(Temporal Difference Learning)을 평가하기 위한 기준 해(Reference Solution)로 활용될 수 있다. 가치 추정과 정책 개선을 분리함으로써 정책 반복법은 고전적 강화학습과 고급 강화학습 아키텍처(Advanced Reinforcement Learning Architecture) 전반에서 핵심적으로 활용되는 원리를 확립한다.

## 03.03 Value Iteration [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

가치 반복법(Value Iteration)은 마르코프 결정 과정(Markov Decision Process, MDP)에서 최적 가치 함수(Optimal Value Function)와 이에 대응하는 최적 정책(Optimal Policy)을 결정하는 기본적인 동적 계획법(Dynamic Programming) 알고리즘이다. 명시적인 정책 평가(Policy Evaluation)와 정책 개선(Policy Improvement)을 교대로 수행하는 정책 반복법(Policy Iteration)과 달리, 가치 반복법은 이러한 연산을 하나의 통합된 반복 갱신(Iterative Update) 과정으로 결합한다. 이러한 접근 방식은 알려진 환경 동역학(Environmental Dynamics)을 활용하여 최적 상태 가치를 직접 근사한다.

가치 반복법의 주요 목표는 V\\\*(s)로 표현되는 최적 상태 가치 함수(Optimal State-Value Function)를 계산하는 것이다. 이 함수는 각 상태에서 획득할 수 있는 최대 기대 누적 할인 보상(Maximum Expected Cumulative Discounted Reward)을 나타낸다. 알고리즘은 특정 정책을 따를 때 발생하는 결과를 평가하는 대신, 각 갱신 단계에서 선택 가능한 최선의 행동을 고려한다. 이러한 최적화 과정(Optimization Process)은 가치 추정값이 벨만 최적 조건(Bellman Optimality Condition)을 충족할 때까지 점진적으로 개선한다.

벨만 최적 방정식(Bellman Optimality Equation)은 상태의 최적 가치를 즉각적인 보상(Immediate Reward)과 할인된 최적 후속 상태 가치(Discounted Optimal Successor-State Value)의 합에 대한 최대 기대값으로 표현함으로써 가치 반복법의 수학적 기반을 확립한다. 알고리즘은 선택 가능한 모든 행동에 대해 발생 가능한 환경 전이(Environmental Transition)의 기대값을 계산한다. 가장 높은 기대 행동 가치(Expected Action Value)가 갱신된 상태 가치가 되며, 이를 통해 탐욕적 최적화(Greedy Optimization)가 재귀적 계산(Recursive Calculation)에 직접 통합된다.

가치 반복법은 일반적으로 모든 비종료 상태(Nonterminal State)의 가치를 0 또는 다른 유계 추정값(Bounded Estimate)으로 초기화하는 것으로 시작한다. 종료 보상(Terminal Reward)이 종료 상태로 진입하는 전이에 의해 표현되는 경우, 종료 상태(Terminal State)의 이후 가치는 0으로 할당된다. 초기화(Initialization)는 수렴에 필요한 반복 횟수에 영향을 미치지만, 표준적인 유한 할인 마르코프 결정 과정(Finite Discounted MDP)의 가정하에서 알고리즘은 초기 추정값과 관계없이 동일한 유일 최적 가치 함수(Unique Optimal Value Function)에 접근한다.

각 반복 단계에서 알고리즘은 상태 공간(State Space)을 순회하며 각 비종료 상태에서 선택 가능한 모든 행동을 평가한다. 기대 행동 가치는 전이 확률(Transition Probability), 즉각적인 보상 및 할인된 후속 상태 가치(Discounted Successor-State Value)를 사용하여 계산된다. 최대 기대 행동 가치가 이전 추정값을 대체한다. 이러한 갱신 연산(Update Operation)을 반복적으로 적용하면 미래 보상에 관한 정보가 환경 전체에 걸쳐 점진적으로 전파된다.

상태 공간 전체를 한 번 순회하는 과정을 일반적으로 스위프(Sweep)라고 한다. 초기 스위프는 주로 즉각적이고 단기적인 보상 정보를 반영하는 반면, 이후의 스위프는 점차 더 먼 미래에 발생하는 결과를 포함한다. 이러한 점진적 전파(Progressive Propagation)를 통해 알고리즘은 즉각적인 이익은 제한적이지만 장기적으로 더 우수한 결과를 제공하는 의사결정을 식별할 수 있다. 이는 강화학습(Reinforcement Learning)에서 순차적 최적화(Sequential Optimization)의 중요성을 보여준다.

할인율(Discount Factor)은 가치 반복법에서 즉각적인 보상과 미래 보상의 상대적인 중요도를 결정한다. 작은 할인율은 단기적인 결과를 강조하며 일반적으로 수렴(Convergence)을 가속하는 반면, 큰 할인율은 유효 계획 범위(Effective Planning Horizon)를 확장한다. 할인율이 엄격하게 1보다 작은 경우, 벨만 최적 연산자(Bellman Optimality Operator)는 최대 노름(Maximum Norm)에 대한 축약 사상(Contraction Mapping)의 특성을 가지며, 유일한 최적 가치 함수로 수렴한다는 것을 보장한다.

수렴은 일반적으로 전체 상태 공간에 걸쳐 연속적인 상태 가치 추정값 사이의 최대 절대 차이(Maximum Absolute Difference)를 계산하여 모니터링한다. 이러한 차이가 사전에 정의된 허용 오차(Predefined Tolerance)보다 작아지면 반복 과정이 종료된다. 작은 허용 오차는 일반적으로 최적 가치 함수에 대한 더 정확한 근사값(Approximation)을 제공하지만, 특히 할인율이 1에 가까워질수록 추가적인 계산 비용(Computational Effort)이 요구된다.

가치 함수가 충분히 수렴한 이후에는 탐욕적 행동 선택(Greedy Action Selection)을 통해 최적 정책 또는 근사 최적 정책(Approximately Optimal Policy)을 추출한다. 알고리즘은 각 상태에서 선택 가능한 모든 행동과 관련된 기대 즉각적 보상(Expected Immediate Reward) 및 할인된 후속 상태 가치를 평가한다. 이러한 기대값을 최대화하는 행동을 선택하면 결정론적 탐욕 정책(Deterministic Greedy Policy)이 생성되며, 여러 행동이 동일한 가치를 갖는 경우 일관된 동률 처리(Consistent Tie-Breaking)를 적용한다.

동기식 가치 반복법(Synchronous Value Iteration)은 이전 스위프의 추정값을 사용하여 갱신된 상태 가치를 계산함으로써 모든 갱신이 동일한 가치 함수에 기반하도록 보장한다. 제자리 가치 반복법(In-Place Value Iteration) 또는 비동기식 가치 반복법(Asynchronous Value Iteration)은 새롭게 계산된 가치를 후속 갱신에 즉시 반영한다. 이러한 대안적인 갱신 전략(Update Strategy)은 메모리 요구량(Memory Requirement)과 수렴 속도(Convergence Speed)에 영향을 미치며, 적절한 상태 갱신 조건(State-Update Condition)하에서는 수렴 보장(Convergence Guarantee)이 유지된다.

WG-RL-01 구현 구조(Implementation Structure)에서 알고리즘 D02로 지정된 가치 반복법은 결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)을 사용하여 구현할 수 있다. 짐나지움(Gymnasium)은 래퍼가 제거된 환경(Unwrapped Environment)의 P 속성을 통해 환경의 전이 모델(Transition Model)에 접근할 수 있도록 한다. 각 상태-행동 항목(State-Action Entry)은 전이 확률, 후속 상태, 보상 및 종료 지시자(Termination Indicator)를 포함하며, 샘플링된 경험(Sampled Experience) 없이 벨만 최적 갱신(Bellman Optimality Update)을 직접 계산할 수 있도록 한다.

프로즌레이크(FrozenLake)에서 가치 반복법은 목표 지점에서 주변 상태로 보상 정보를 전파하고 효과적인 경로 탐색 의사결정(Navigation Decision)을 점진적으로 식별한다. 구멍(Hole)과 기타 종료 결과(Terminal Outcome)는 전이 보상(Transition Reward) 및 종료 조건(Termination Condition)을 통해 최종 가치 분포(Value Distribution)에 영향을 미친다. 특정 상태 전이로 인해 에피소드(Episode)가 종료되는 경우, 누적 보상(Cumulative Reward)이 잘못 추정되는 것을 방지하기 위해 미래 가치의 기여분을 제외해야 한다.

4×4 및 8×8 격자 구조(Grid Configuration)의 결정론적 프로즌레이크 환경을 비교하면 상태 공간의 크기(State-Space Size)와 계산 복잡도(Computational Complexity) 사이의 관계를 확인할 수 있다. 더 큰 환경은 일반적으로 스위프당 더 많은 상태 갱신을 요구하며, 보상 정보가 전파되기 위해 추가적인 스위프가 필요할 수 있다. 실험 측정 지표(Experimental Metric)에는 반복 횟수(Iteration Count), 실행 시간(Execution Time), 벨만 잔차(Bellman Residual), 최종 가치 추정값 및 추출된 정책의 성능(Extracted Policy Performance)이 포함되어야 한다.

가치 반복법의 계산 복잡도는 상태의 수, 선택 가능한 행동의 수, 가능한 후속 상태의 수에 따라 결정된다. 밀집 전이 모델(Dense Transition Model)의 경우 전체 스위프의 최악 계산 비용(Worst-Case Computational Cost)은 행동의 수에 상태 수의 제곱을 곱한 값에 비례한다. 희소 전이 표현(Sparse Transition Representation)은 전이 확률이 0이 아닌 결과로 계산 범위를 제한함으로써 계산 효율성(Computational Efficiency)을 향상시킨다.

정책 반복법과 비교할 때 가치 반복법은 탐욕적 개선(Greedy Improvement)을 수행하기 전에 중간 정책(Intermediate Policy)을 완전히 평가하는 과정을 생략한다. 따라서 각각의 스위프는 일반적으로 완전한 정책 반복 주기(Policy Iteration Cycle)보다 적은 계산량을 요구하지만, 유사한 해에 도달하기 위해 더 많은 스위프가 필요할 수 있다. 두 알고리즘의 상대적 효율성(Relative Efficiency)은 환경 동역학, 할인율, 수렴 허용 오차 및 수치적 구현 전략(Numerical Implementation Strategy)에 따라 달라진다.

수학적 보장(Mathematical Guarantee)에도 불구하고 가치 반복법은 충분히 완전한 환경 모델에 대한 접근과 상태 공간의 반복적인 처리를 요구한다. 연속적 환경(Continuous Environment), 고차원 환경(High-Dimensional Environment) 또는 알려지지 않은 환경(Unknown Environment)에서는 정확한 계산(Exact Computation)이 점차 어려워진다. 이러한 한계는 근사 가치 반복법(Approximate Value Iteration), 샘플링 기반 벨만 갱신(Sampling-Based Bellman Update), 함수 근사(Function Approximation)의 필요성을 제시하며, 큐 학습(Q-Learning)과 심층 가치 기반 강화학습(Deep Value-Based Reinforcement Learning)으로 이어지는 중요한 개념적 연결을 제공한다.

궁극적으로 가치 반복법은 최적 순차적 의사결정(Optimal Sequential Decision-Making)을 위한 엄밀한 기준을 확립한다. 수렴된 최적 가치 함수 V\\\*(s)는 정책 반복법을 비교하고 이후의 몬테카를로 방법(Monte Carlo Methods)과 시간차 학습(Temporal Difference Learning) 알고리즘을 검증하기 위한 벤치마크(Benchmark)를 제공한다. 가치 추정(Value Estimation)과 탐욕적 최적화를 재귀적 갱신(Recursive Update) 과정에 통합함으로써 가치 반복법은 고전적 강화학습(Classical Reinforcement Learning)과 현대적 강화학습(Modern Reinforcement Learning) 모두에서 핵심적으로 활용되는 원리를 보여준다.

## 03.04 Policy vs Value Iteration Comparison [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

정책 반복법(Policy Iteration)과 가치 반복법(Value Iteration)은 완전한 환경 동역학(Environmental Dynamics)을 사용할 수 있는 경우 마르코프 결정 과정(Markov Decision Process, MDP)을 해결하기 위한 두 가지 기본적인 동적 계획법(Dynamic Programming) 알고리즘이다. 두 알고리즘 모두 기대 누적 할인 보상(Expected Cumulative Discounted Reward)을 최대화하는 최적 정책(Optimal Policy)을 결정하는 것을 목표로 한다. 그러나 정책 평가, 정책 개선, 가치 추정, 계산 연산 및 수렴 절차를 구성하는 방식에서는 상당한 차이가 있다.

WG-RL-01 구현 구조(Implementation Structure)에서 알고리즘 D01로 지정된 정책 반복법은 명시적인 정책 평가(Policy Evaluation)와 정책 개선(Policy Improvement)을 교대로 수행한다. 평가 과정에서 알고리즘은 현재 정책과 관련된 가치 함수(Value Function)를 추정한다. 개선 과정에서는 평가된 상태 가치를 사용하여 탐욕적 정책(Greedy Policy)을 구성한다. 이러한 연산은 정책이 안정화될 때까지 지속되며, 정확한 평가와 표준적인 가정하에서 정책의 안정화는 최적성(Optimality)을 의미한다.

알고리즘 D02로 지정된 가치 반복법은 가치 추정(Value Estimation)과 탐욕적 정책 개선(Greedy Policy Improvement)을 하나의 재귀적 갱신(Recursive Update) 과정으로 통합한다. 중간 정책(Intermediate Policy)을 완전히 평가하는 대신, 알고리즘은 벨만 최적 방정식(Bellman Optimality Equation)을 각 상태에 직접 적용한다. 반복적인 갱신을 통해 최적 가치 함수(Optimal Value Function)를 점진적으로 근사하며, 가치 추정값이 충분히 수렴한 이후 탐욕적 정책을 추출한다.

두 알고리즘의 수학적 차이는 서로 다른 벨만 연산자(Bellman Operator)를 사용하는 데서 발생한다. 정책 반복법은 평가 과정에서 벨만 기대 연산자(Bellman Expectation Operator)를 적용하고, 개선 과정에서 탐욕적 행동 선택(Greedy Action Selection)을 수행한다. 가치 반복법은 기대 행동 가치(Expected Action Value)를 직접 최대화하는 벨만 최적 연산자(Bellman Optimality Operator)를 반복적으로 적용한다. 두 접근 방식은 궁극적으로 동일한 벨만 최적 조건(Bellman Optimality Condition)과 최적 가치 함수를 목표로 한다.

두 알고리즘의 수렴 메커니즘(Convergence Mechanism)은 서로 다른 계산 구조(Computational Structure)를 반영한다. 정확한 정책 반복법(Exact Policy Iteration)은 단조 정책 개선(Monotonic Policy Improvement)을 달성하며, 일관된 동률 처리(Consistent Tie-Breaking)가 적용되는 유한 할인 마르코프 결정 과정(Finite Discounted MDP)에서 유한한 횟수의 개선 단계를 거쳐 수렴한다. 가치 반복법은 일반적으로 가치 추정 오차(Value Estimation Error)의 반복적인 축소를 통해 점근적으로 수렴(Asymptotic Convergence)하며, 실질적인 종료 시점을 결정하기 위해 수치적 허용 오차(Numerical Tolerance)를 요구한다.

종료 조건(Termination Condition)에서도 차이가 나타난다. 정책 반복법은 일반적으로 충분히 정확한 평가 이후 탐욕적 개선(Greedy Improvement)이 현재 정책에 어떠한 변화도 발생시키지 않을 때 종료된다. 가치 반복법은 연속적인 가치 추정값 사이의 차이 또는 벨만 잔차(Bellman Residual)가 사전에 정의된 임계값(Predefined Threshold)보다 작아질 때 종료된다. 따라서 정책 안정성(Policy Stability)과 수치적 가치 수렴(Numerical Value Convergence)은 추가적인 계산이 필요한지를 결정하는 서로 다른 기준을 나타낸다.

계산 효율성(Computational Efficiency)은 각 알고리즘의 반복 주기(Algorithmic Cycle)에서 수행되는 작업량에 따라 결정된다. 정책 반복법은 하나의 정책 개선 단계를 완료하기 전에 다수의 평가 스위프(Evaluation Sweep)를 요구할 수 있다. 가치 반복법은 모든 스위프에서 탐욕적 최적화(Greedy Optimization)를 수행함으로써 중간 정책에 대한 완전한 평가를 생략한다. 가치 반복법은 더 많은 스위프를 요구하는 경우가 많지만, 각각의 스위프는 일반적으로 전체 정책 반복 주기(Policy Iteration Cycle)보다 적은 계산량을 요구한다.

밀집 전이 모델(Dense Transition Model)의 경우 전체 벨만 스위프(Bellman Sweep)의 최악 계산 복잡도(Worst-Case Computational Complexity)는 행동의 수에 상태 수의 제곱을 곱한 값에 비례한다. 결정론적 정책(Deterministic Policy)에 대한 정책 평가는 각 상태에서 선택된 행동만 고려함으로써 이러한 계산 비용을 감소시킬 수 있다. 그러나 정책 개선과 가치 반복법은 선택 가능한 모든 행동을 평가해야 하므로 전이 희소성(Transition Sparsity)이 계산 효율성을 결정하는 중요한 요소가 된다.

작은 이산 환경(Discrete Environment)에서는 두 알고리즘의 메모리 요구량(Memory Requirement)을 일반적으로 쉽게 관리할 수 있다. 정책 반복법은 정책 표현(Policy Representation)과 이에 대응하는 상태 가치 함수(State-Value Function)를 명시적으로 유지한다. 가치 반복법은 주로 상태 가치 테이블(State-Value Table)을 기반으로 동작하며 이후 정책을 추출할 수 있다. 두 방법 모두 전이 모델(Transition Model)에 대한 접근을 요구하며, 환경의 상태 공간(State Space)이 확장됨에 따라 전이 모델의 저장 공간 요구량(Storage Requirement)이 전체 메모리 사용량을 지배할 수 있다.

두 접근 방식의 관계는 일반화된 정책 반복법(Generalized Policy Iteration, GPI)과 수정된 정책 반복법(Modified Policy Iteration)을 통해 명확하게 이해할 수 있다. 수정된 정책 반복법은 정책 개선 이전에 수행하는 정책 평가 스위프의 횟수를 제한함으로써 완전한 정책 평가와 직접적인 최적성 갱신(Optimality Update) 사이의 중간 전략을 구성한다. 가치 반복법은 이러한 관계의 극단적인 형태로 해석할 수 있으며, 각 상태 갱신에서 평가 과정이 단일 최적성 백업(Optimality Backup)으로 축소된다.

4×4 및 8×8 격자 구조(Grid Configuration)의 결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)을 사용하여 통제된 실험적 비교(Controlled Experimental Comparison)를 수행할 수 있다. 두 알고리즘은 동일한 전이 모델, 보상 정의(Reward Definition), 할인율(Discount Factor), 종료 상태 처리(Terminal-State Handling) 및 초기 가치 추정값(Initial Value Estimate)을 사용해야 한다. 관찰된 성능 차이가 일관되지 않은 실험 조건이 아닌 알고리즘 자체의 동작 특성을 반영하도록 정책 초기화(Policy Initialization)와 동률 처리 규칙(Tie-Breaking Convention)도 문서화해야 한다.

실험 측정 지표(Experimental Metric)에는 전체 상태 갱신 횟수(State Update Count), 행동 평가 횟수(Action Evaluation Count), 정책 개선 주기(Policy Improvement Cycle), 평가 스위프 횟수, 실행 시간(Execution Time) 및 최종 벨만 잔차가 포함되어야 한다. 정책 반복 주기는 가치 반복 스위프(Value Iteration Sweep)와 상당히 다른 연산으로 구성되므로 단순히 반복 횟수(Iteration Count)만 비교하면 잘못된 해석을 초래할 수 있다. 계산 측정값의 정규화(Normalization)는 서로 다른 환경 크기에서 알고리즘의 효율성을 더욱 의미 있게 평가할 수 있도록 한다.

해의 품질(Solution Quality)은 도출된 상태 가치 함수와 추출된 정책(Extracted Policy)을 비교하여 평가해야 한다. 동일한 마르코프 결정 과정의 가정과 충분히 정확한 계산 조건에서 두 알고리즘은 동일한 최적 가치 함수 V\\\*에 접근해야 한다. 그러나 동일한 가치를 갖는 대안적인 행동이 존재하는 상태에서는 서로 다른 최적 행동(Optimal Action)이 나타날 수 있다. 따라서 정책 일치도(Policy Agreement)만으로는 정확성(Correctness)을 확립하기에 충분하지 않으며, 기대 반환값(Expected Return)도 함께 비교해야 한다.

동적 계획법을 통해 획득한 최적 가치 함수는 이후의 몬테카를로 방법(Monte Carlo Methods)과 시간차 학습(Temporal Difference Learning) 실험을 위한 수치적 기준(Numerical Reference)을 제공한다. 제04장과 제05장에서 예측 방법(Prediction Method)은 평가 대상 정책의 정확한 가치 함수(Exact Value Function)와 비교해야 하며, 제어 방법(Control Method)은 최적 가치 함수 V\\\*와 비교할 수 있다. 최대 절대 오차(Maximum Absolute Error), 평균 절대 오차(Mean Absolute Error, MAE), 평균 제곱근 오차(Root Mean Squared Error, RMSE)는 유용한 정량적 검증 기준(Quantitative Validation Criteria)을 제공한다.

기준 기반 검증(Reference-Based Validation)은 엔지니어가 구현 오류(Implementation Error)와 통계적 추정 오차(Statistical Estimation Error)를 구분할 수 있도록 한다. 잘못된 보상 처리(Reward Handling), 종료 상태 부트스트래핑(Terminal-State Bootstrapping), 전이 확률(Transition Probability) 또는 할인율은 동적 계획법의 해와 체계적인 편차(Systematic Deviation)를 발생시킬 수 있다. 샘플링 기반 알고리즘(Sampling-Based Algorithm)은 제한된 경험, 탐색(Exploration) 및 분산(Variance)으로 인해 일시적인 편차를 나타낼 수 있으므로 신뢰할 수 있는 해석을 위해 일관된 평가 프로토콜(Evaluation Protocol)이 필수적이다.

알고리즘 선택(Algorithm Selection)은 대상 환경의 구조와 계산적 특성(Computational Characteristics)을 반영해야 한다. 정책 평가를 효율적으로 수행할 수 있고 상대적으로 적은 횟수의 정책 개선 주기가 필요한 경우 정책 반복법이 유리할 수 있다. 계산 비용이 낮은 점진적 갱신(Incremental Update), 단순한 구현(Simple Implementation) 또는 유연한 종료 조건(Flexible Stopping Condition)이 중요한 경우에는 가치 반복법이 더 적합할 수 있다. 모든 유한 마르코프 결정 과정에서 보편적으로 우수한 알고리즘은 존재하지 않는다.

궁극적으로 정책 반복법과 가치 반복법은 고전적 강화학습(Classical Reinforcement Learning)을 위한 상호 보완적인 기반(Complementary Foundation)을 확립한다. 두 알고리즘이 동일한 최적 가치 함수에 도달한다는 특성은 모델 기반 계획(Model-Based Planning) 구현의 정확성을 검증하기 위한 신뢰할 수 있는 기준을 제공한다. 또한 두 알고리즘의 계산적 한계(Computational Limitation)는 더 크거나 알려지지 않은 환경에서 샘플링 기반 예측(Sampling-Based Prediction), 점진적 학습(Incremental Learning), 함수 근사(Function Approximation)가 필요한 이유를 설명하며, 몬테카를로 방법과 시간차 학습으로 이어지는 직접적인 개념적 전환(Conceptual Transition)을 확립한다.

## 03.05 Limits of Exact DP and the Need for Sampling

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

정확한 동적 계획법(Exact Dynamic Programming)은 완전한 환경 모델(Environment Model)을 사용할 수 있는 경우 순차적 의사결정 문제(Sequential Decision-Making Problem)를 해결하기 위한 엄밀한 수학적 프레임워크(Mathematical Framework)를 제공한다. 정책 평가(Policy Evaluation), 정책 반복법(Policy Iteration), 가치 반복법(Value Iteration)은 유한 마르코프 결정 과정(Finite Markov Decision Process, MDP)에서 최적 해(Optimal Solution)를 결정할 수 있다. 그러나 명시적인 환경 동역학(Environmental Dynamics)과 상태 공간 전체에 대한 계산(Exhaustive State-Space Computation)에 의존하는 특성은 실제 강화학습(Reinforcement Learning) 응용 분야에서 상당한 한계를 발생시킨다.

정확한 동적 계획법의 첫 번째 주요 한계는 전이 확률(Transition Probability)과 보상 함수(Reward Function)에 대한 완전한 지식을 요구한다는 것이다. 모든 벨만 갱신(Bellman Update)은 가능한 후속 상태(Successor State) 전체에 걸쳐 선택 가능한 행동의 기대 결과(Expected Outcome)에 의존한다. 실제 환경에서는 이러한 확률과 보상이 알려지지 않았거나 부분적으로만 관측 가능하거나 정확하게 추정하기 어려운 경우가 많으므로 고전적 동적 계획법(Classical Dynamic Programming) 알고리즘을 직접 적용하기 어렵다.

두 번째 한계는 상태 변수(State Variable)의 수가 증가함에 따라 계산 요구량(Computational Requirement)이 급격하게 증가하는 현상을 설명하는 차원의 저주(Curse of Dimensionality)에서 발생한다. 개별 변수가 상대적으로 적은 수의 가능한 값을 갖더라도, 이러한 변수들의 조합은 방대한 상태 공간(State Space)을 형성할 수 있다. 로봇 시스템(Robotic System), 자율주행 차량(Autonomous Vehicle), 산업 제어 응용 분야(Industrial Control Application)는 이러한 복잡성을 빈번하게 나타내므로 모든 상태를 열거하는 전수 상태 열거(Exhaustive State Enumeration)가 현실적으로 어려워진다.

계산 복잡도(Computational Complexity)는 정확한 동적 계획법의 확장성(Scalability)을 추가적으로 제한한다. 밀집 전이 모델(Dense Transition Model)의 경우 전체 벨만 최적 스위프(Bellman Optimality Sweep)는 행동의 수에 상태 수의 제곱을 곱한 값에 비례하는 계산을 요구한다. 희소 전이 표현(Sparse Transition Representation)을 활용하면 이러한 계산 부담을 줄일 수 있지만, 대규모 상태 공간에서 반복적인 스위프(Sweep)를 수행하려면 여전히 상당한 처리 시간(Processing Time)과 계산 자원(Computational Resource)이 필요할 수 있다.

메모리 사용량(Memory Consumption)은 또 다른 중요한 제약 조건(Constraint)을 나타낸다. 고전적 테이블 기반 알고리즘(Classical Tabular Algorithm)은 명시적인 상태 가치 함수(State-Value Function), 정책(Policy), 환경 전이 모델(Environmental Transition Model)을 유지한다. 이러한 표현 방식은 결정론적 프로즌레이크(Deterministic FrozenLake)와 같은 작은 환경에서는 쉽게 관리할 수 있지만, 환경 복잡도(Environmental Complexity)가 증가함에 따라 저장 공간 요구량(Storage Requirement)이 크게 증가한다. 연속 상태 및 행동 공간(Continuous State and Action Space)은 일반적으로 이산화(Discretization) 또는 근사(Approximation)를 도입하지 않고는 유한한 테이블로 표현할 수 없다.

정확한 동적 계획법은 환경 모델이 기반이 되는 의사결정 과정(Decision Process)을 적절하게 표현한다는 가정에도 의존한다. 실제 시스템에서는 센서 불확실성(Sensor Uncertainty), 변화하는 운용 조건(Operating Condition), 기계적 외란(Mechanical Disturbance), 모델링되지 않은 상호작용(Unmodeled Interaction)으로 인해 예측 결과(Predicted Outcome)와 실제 결과(Actual Outcome) 사이에 불일치가 발생할 수 있다. 따라서 부정확한 모델 내에서 최적인 정책이라도 물리적 환경(Physical Environment)에 배포되었을 때 낮은 성능을 나타낼 수 있다.

또 다른 실용적 한계는 실제 의사결정과의 관련성에 관계없이 모든 상태를 균일하게 처리한다는 점이다. 고전적 동기식 동적 계획법(Classical Synchronous Dynamic Programming)은 방문 빈도가 매우 낮거나 관련 초기 조건(Initial Condition)에서 도달할 수 없는 상태까지 포함하여 모든 상태를 반복적으로 갱신한다. 이러한 계산은 제한적인 실용적 이점만을 제공할 수 있으므로, 자주 방문하는 상태 또는 가치 추정 오차(Value Estimation Error)가 큰 상태에 우선순위를 부여하는 선택적 갱신 전략(Selective Update Strategy)의 필요성을 제시한다.

샘플링 기반 강화학습(Sampling-Based Reinforcement Learning)은 전수 열거(Exhaustive Enumeration) 대신 관측되거나 시뮬레이션된 경험(Observed or Simulated Experience)을 통해 기대 결과를 추정함으로써 이러한 한계에 대응한다. 에이전트(Agent)는 가능한 모든 전이를 계산하는 대신 개별 상태 전이(State Transition), 행동(Action), 보상(Reward)을 수집한다. 이러한 샘플(Sample)은 환경 동역학에 관한 통계적 정보(Statistical Information)를 제공하며, 명시적으로 정의된 전이 확률 모델(Transition Probability Model) 없이도 가치 추정(Value Estimation)과 정책 개선(Policy Improvement)을 수행할 수 있도록 한다.

전체 백업(Full Backup)과 샘플 백업(Sample Backup)의 차이는 동적 계획법에서 경험 기반 학습(Experience-Based Learning)으로 이어지는 근본적인 전환을 나타낸다. 전체 백업은 가능한 모든 후속 상태에 대한 기대값(Expectation)을 계산하는 반면, 샘플 백업은 관측된 전이(Observed Transition)를 사용하여 해당 기대값의 추정값(Estimate)을 구성한다. 개별 샘플 갱신(Sample Update)은 통계적 불확실성(Statistical Uncertainty)을 포함할 수 있지만, 반복적인 관측을 통해 추정 정확도(Estimation Accuracy)를 점진적으로 향상시킬 수 있다.

다음 장에서 소개되는 몬테카를로 방법(Monte Carlo Methods)은 완전한 에피소드(Complete Episode)에서 수집된 누적 보상(Cumulative Reward)을 사용하여 가치 함수를 추정한다. 이러한 방법은 알려진 전이 확률이나 기존 후속 상태 가치 추정값에 의존하는 대신, 관측된 반환값(Observed Return)의 경험적 평균(Empirical Average)을 계산한다. 모델 프리(Model-Free) 특성은 알려지지 않은 환경(Unknown Environment)에서도 학습을 가능하게 하지만, 높은 반환값 분산(Return Variance)과 에피소드 종료(Episode Completion)에 대한 의존성은 학습 효율성(Learning Efficiency)을 감소시킬 수 있다.

시간차 학습(Temporal Difference Learning, TD Learning)은 부트스트래핑(Bootstrapping)을 통해 관측된 보상(Observed Reward)과 기존 가치 추정값(Existing Value Estimate)을 결합함으로써 샘플링 기반 추정(Sampling-Based Estimation)을 확장한다. 몬테카를로 방법과 달리 시간차 학습 알고리즘은 에피소드가 종료되기 이전에도 가치 함수를 갱신할 수 있다. 이러한 점진적 학습 메커니즘(Incremental Learning Mechanism)은 환경과의 지속적인 상호작용(Continuous Interaction)을 지원하며, 온라인 예측(Online Prediction), 적응형 제어(Adaptive Control), 모델 프리 강화학습(Model-Free Reinforcement Learning)을 위한 실용적인 기반을 확립한다.

샘플링은 정확한 동적 계획법에서 상대적으로 두드러지지 않는 새로운 과제를 발생시키며, 특히 추정 분산(Estimation Variance), 탐색 요구사항(Exploration Requirement), 불완전한 상태-행동 공간 포괄성(Incomplete State-Action Coverage)이 이에 해당한다. 에이전트는 효과적인 의사결정과 상대적으로 열등한 대안을 구분하기 위해 충분한 정보를 포함하는 경험(Informative Experience)을 수집해야 한다. 따라서 탐색 전략(Exploration Strategy), 학습률 스케줄(Learning-Rate Schedule), 적절한 수렴 조건(Convergence Condition)은 신뢰할 수 있는 샘플링 기반 강화학습의 필수 구성 요소가 된다.

샘플링만으로는 차원의 저주를 제거할 수 없다. 테이블 기반 학습 방법(Tabular Learning Method)은 여전히 개별 상태 또는 상태-행동 쌍(State-Action Pair)에 대한 명시적인 표현(Explicit Representation)을 요구하기 때문이다. 함수 근사(Function Approximation)는 매개변수화된 표현(Parameterized Representation)을 사용하여 관련 상태들 사이에서 가치 추정값을 일반화(Generalization)함으로써 이러한 잔여 한계에 대응한다. 이러한 발전 과정은 고전적 강화학습을 대규모 및 연속적 의사결정 환경(Large-Scale and Continuous Decision-Making Environment)으로 확장하기 위한 개념적 기반(Conceptual Foundation)을 확립한다.

이러한 한계에도 불구하고 정확한 동적 계획법은 샘플링 기반 알고리즘(Sampling-Based Algorithm)을 검증하기 위한 기준으로서 여전히 필수적이다. 결정론적 프로즌레이크 환경에서 정책 반복법과 가치 반복법을 통해 획득한 최적 가치 함수(Optimal Value Function)는 제어 방법(Control Method)을 위한 수치적 벤치마크(Numerical Benchmark)를 제공한다. 예측 방법(Prediction Method)의 경우 정확한 정책 평가(Exact Policy Evaluation)가 이에 대응하는 기준을 제공함으로써 추정 오차(Estimation Error)와 구현 정확성(Implementation Correctness)을 체계적으로 분석할 수 있도록 한다.

궁극적으로 정확한 동적 계획법에서 샘플링 기반 강화학습으로의 전환은 전수 모델 기반 계산(Exhaustive Model-Based Computation)에서 경험을 통한 통계적 학습(Statistical Learning Through Experience)으로의 변화를 의미한다. 동적 계획법은 벨만 갱신, 정책 개선 및 최적성(Optimality)에 관한 수학적 원리(Mathematical Principle)를 확립하는 반면, 몬테카를로 방법과 시간차 학습은 완전한 환경 모델과 전수 계산(Exhaustive Computation)을 사용할 수 없는 환경에서도 이러한 원리를 적용할 수 있도록 확장한다.
