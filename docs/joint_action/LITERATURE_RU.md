# Научные основания альтернатив Joint

Обзор охватывает контекстные и комбинаторные бандиты, ограничения ресурсов,
цензурирование, задержки и изменение среды. Ни одна найденная работа не
предоставляет готовую теорему одновременно для исторического произведения
маргиналов Joint, его pending-design, селективного feedback, нескольких
невозобновляемых квот и произвольной нестационарности. Поэтому заимствуемые
механизмы и новые утверждения разделяются.

Источники проверены по arXiv, страницам конференций и издателей 27–28 ноября
2026 года. DOI arXiv обозначает идентификатор препринта, не рецензирование.
Классические работы нужны для предпосылок; более новые — для ограничений и
путей развития. Каталог не является систематическим обзором всех публикаций
и не доказывает мировую первичность новой комбинации.

## Линейные модели и exploration

1. **Li, Chu, Langford, Schapire, 2010.**
   [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146).
   WWW; [DOI 10.1145/1772690.1772758](https://doi.org/10.1145/1772690.1772758).
   Основа — обучение награды действия по контексту. Переносится идея
   contextual selection, но не независимость proof-путей и не готовая
   ресурсная гарантия. Новое направление — контекст roster и совместное A.

2. **Abbasi-Yadkori, Pál, Szepesvári, 2011.**
   [Improved Algorithms for Linear Stochastic Bandits](https://proceedings.neurips.cc/paper_files/paper/2011/hash/e1d5be1c7f2f456670de3d53c7b54f4a-Abstract.html).
   NeurIPS 24. Заимствуется self-normalized доверительное множество для
   предсказуемых признаков и martingale-разностей. В completed OFUL дизайн
   обновляется только с доставленной меткой. Линейность и норма параметра
   объявлены; на произвольный дрейф либо факторизованный Joint теорема не переносится.

3. **Foster, Rakhlin, 2020.**
   [Beyond UCB: Optimal and Efficient Contextual Bandits with Regression Oracles](https://proceedings.mlr.press/v119/foster20a.html).
   ICML, PMLR 119:3199–3210. SquareCB переводит оценки регрессии в inverse-gap
   распределение действий. Заимствуется явная рандомизация с propensity.
   Новая комбинация использует лагранжевы scores и совместную награду.
   Для её общей гарантии всё ещё нужен подходящий online regression regret;
   одной реализации формулы вероятностей недостаточно.

4. **Lee, Yun, Jun, 2024.**
   [Improved Regret Bounds of (Multinomial) Logistic Bandits via Regret-to-Confidence-Set Conversion](https://proceedings.mlr.press/v238/lee24d.html).
   AISTATS, PMLR 238:4474–4482. Перспектива — GLM полной награды либо hazard
   вместо линейной вероятности с clipping. Заимствуется подход к доверительным
   множествам. Новая модель должна учитывать признаки действия и roster;
   drift и missingness требуют дополнительного анализа. GLM не вводится
   только ради более сложного названия.

## Комбинаторика и корреляция

5. **Chen, Wang, Yuan, 2013.**
   [Combinatorial Multi-Armed Bandit: General Framework and Applications](https://proceedings.mlr.press/v28/chen13a.html).
   ICML, PMLR 28(1):151–159. Semi-bandit feedback объясняет ценность именных
   квитанций выбранных путей. Для использования модели средних необходимы
   её условия на ожидаемую награду и reward oracle. Произвольный зависимый
   AND/OR нельзя обосновать одним названием CMAB.

6. **Perrault, Valko, Perchet, 2020.**
   [Covariance-adapting algorithm for semi-bandits with application to sparse outcomes](https://proceedings.mlr.press/v125/perrault20a.html).
   COLT, PMLR 125:3152–3184. Показывает содержательность оценки ковариационной
   структуры по совместным наблюдениям. Для Collector нужно сначала проверить
   число совместно выбранных пар и отличить covariance от вероятности полного
   нелинейного покрытия. Новое применение не может подставлять невыбранные пути.

7. **Xu, Lu, Song, 2025.**
   [Linear Contextual Bandits With Interference](https://proceedings.mlr.press/v267/xu25v.html).
   ICML, PMLR 267:69545–69582. Интерференция означает влияние совместного
   выбора на исход отдельной единицы. Это аргумент моделировать A целиком и
   включить action-dependent нагрузку в стресс-проверку. Их конкретная
   линейная interference-модель не объявляется установленной для трёх ВМ.

## Задержки и цензурирование

8. **Kaplan, Meier, 1958.**
   [Nonparametric Estimation from Incomplete Observations](https://doi.org/10.1080/01621459.1958.10501452).
   JASA 53:457–481. Основание — разделение события и правого цензурирования,
   учёт множества риска. Заимствуется survival-представление времени полного
   покрытия; новая единица наблюдения — выбранное совместное действие.
   Неинформативность цензурирования условно на контекст требует отдельной проверки.

9. **Joulani, György, Szepesvári, 2013.**
   [Online Learning under Delayed Feedback](https://proceedings.mlr.press/v28/joulani13.html).
   ICML, PMLR 28(3):1453–1461. Задержка меняет обучение и regret, даже если
   текущая цена расхода известна. Заимствуется причинное отделение выбора и
   доставки. В реализации сохраняются исходные контекст, прогноз и время
   генерации; общие мета-теоремы не заменяют доказательство для ресурсной политики.

10. **Vernade, Cappé, Perchet, 2017.**
    [Stochastic Bandit Models for Delayed Conversions](https://arxiv.org/abs/1706.09186v3).
    UAI; [DOI препринта](https://doi.org/10.48550/arXiv.1706.09186).
    В исходной модели распределение задержек известно. Полезно различие
    между ещё не доставленной меткой, отсутствием события и постоянным
    цензурированием. В Collector это распределение заранее неизвестно,
    поэтому нельзя просто применить поправку на известный delay CDF.

11. **Vernade et al., 2020.**
    [Linear bandits with Stochastic Delayed Feedback](https://proceedings.mlr.press/v119/vernade20a.html).
    ICML, PMLR 119:9712–9721. OTFLinUCB/OTFLinTS рассматривают частично
    наблюдаемые задержки и цензурирование. Заимствуется постановка процесса
    наблюдаемости. Наши timeout при заданном proof-дедлайне отличаются от
    рекламных конверсий; одинаковая терминология не делает likelihood одинаковой.

## Изменение среды и выбор памяти

12. **Russac, Vernade, Cappé, 2019.**
    [Weighted Linear Bandits for Non-Stationary Environments](https://arxiv.org/abs/1909.09146).
    NeurIPS 32. Заимствуется взвешенная статистическая геометрия с квадратами
    весов. Это основание аудита v0.7.1, а не доказательство достаточности
    постоянного discount. Новый ансамбль меняет предпочтительную память по
    наблюдаемой prequential-ошибке.

13. **Zhao, Zhang, Jiang, Zhou, 2021, исправленная редакция.**
    [A Simple Approach for Non-stationary Linear Bandits](https://arxiv.org/abs/2103.05324v2).
    [DOI препринта](https://doi.org/10.48550/arXiv.2103.05324).
    Авторы обнаруживают техническую ошибку в раннем анализе и получают
    исправленную оценку порядка T^(3/4) P_T^(1/4). Поэтому старое утверждение
    о minimax-оптимальном dynamic regret нельзя некритически копировать в
    диплом. Геометрическое утверждение о квадрате весов от этого не исчезает.

14. **Wang, Zhao, Zhou, 2023.**
    [Revisiting Weighted Strategy for Non-stationary Parametric Bandits](https://arxiv.org/abs/2303.02691v2).
    AISTATS; [DOI препринта](https://doi.org/10.48550/arXiv.2303.02691).
    Уточняет анализ weighted-подходов и связь сложности с нелинейностью.
    Перспектива — получить отдельную drift-оценку будущей GLM/hazard-модели.
    Переносить итоговый rate на адаптивно цензурированный Joint оснований нет.

15. **Wei, Luo, 2021.**
    [Non-stationary Reinforcement Learning without Prior Knowledge: an Optimal Black-box Approach](https://proceedings.mlr.press/v134/wei21b.html).
    COLT, PMLR 134:4300–4354. Заимствуется идея адаптации без знания количества
    изменений через проверяемые базовые алгоритмы. Это более строгий путь к
    теории, чем oracle-reset на раунде 40. Наш fixed-share ensemble значительно
    проще и не называется реализацией MASTER.

16. **Bifet, Gavaldà, 2007.**
    [Learning from Time-Changing Data with Adaptive Windowing](https://doi.org/10.1137/1.9781611972771.42).
    SIAM SDM:443–448. ADWIN мотивирует изменяемую память по обнаруженным
    расхождениям. Для bandit нужны проверки именно условных распределений:
    изменение частоты выбранных действий само меняет агрегированный поток
    ошибок. Простой CUSUM по всем accepted без поправки может реагировать
    на смену policy mix, а не среды.

17. **Wang, Xie, Chen, Lui, Zhou, 2024.**
    [Variance-Dependent Regret Bounds for Non-stationary Linear Bandits](https://arxiv.org/abs/2403.10732).
    [DOI препринта](https://doi.org/10.48550/arXiv.2403.10732).
    Перспектива — учитывать одновременно изменение среднего и дисперсию.
    Это особенно уместно для неодинаковой информативности редких пар.
    Будущая адаптация должна оценивать доступную дисперсию, а не получать
    её из полного латентного симулятора.

## Ограниченные ресурсы и их цена

18. **Badanidiyuru, Kleinberg, Slivkins.**
    [Bandits with Knapsacks](https://arxiv.org/abs/1305.2545).
    Препринт 2013; журнальная версия JACM 2018. Основное заимствование —
    сравнение с допустимой политикой распределения ресурсов, а не только с
    лучшим fixed arm. В Collector административные M/C и прикладные B
    требуют разных моделей стоимости и жёстких guards.

19. **Agrawal, Devanur, 2016.**
    [Linear Contextual Bandits with Knapsacks](https://arxiv.org/abs/1507.06738v2).
    NeurIPS; [DOI препринта](https://doi.org/10.48550/arXiv.1507.06738).
    Основа связи контекста, награды, векторного потребления и dual-оптимизации.
    Наши фиксированные известные book-costs проще общей модели, а нелинейное
    зависимое покрытие сложнее линейной награды. Готовая гарантия не наследуется.

20. **Liu, Jiang, Li, 2022.**
    [Non-stationary Bandits with Knapsacks](https://proceedings.neurips.cc/paper_files/paper/2022/hash/69469da823348084ca8933368ecbf676-Abstract-Conference.html).
    NeurIPS 35; [DOI 10.52202/068431-1202](https://doi.org/10.52202/068431-1202).
    Обычного variation budget недостаточно для общего sublinear regret с
    невозобновляемыми ресурсами. Это ограничивает универсальные обещания
    адаптации: прогноз будущей ценности запаса требует дополнительных условий.
    В нашей DP-рекурсии iid-предпосылка объявлена, а не скрыта.

21. **Balseiro, Lu, Mirrokni.**
    [The Best of Many Worlds: Dual Mirror Descent for Online Allocation Problems](https://doi.org/10.1287/opre.2021.2242).
    Online 2022, Operations Research 71(1):101–119, 2023.
    Заимствуются ресурсные цены и online mirror descent как самостоятельный
    слой управления. Отличие исследования — оценка награды через наблюдаемый
    полный исход и сравнение цены с конечногоризонтной opportunity cost.
    Их input-модели нельзя автоматически считать моделью наших нагрузок.

22. **Slivkins, Sankararaman, Foster, 2023.**
    [Contextual Bandits with Packing and Covering Constraints: A Modular Lagrangian Approach via Regression](https://proceedings.mlr.press/v195/foster23c.html).
    COLT, PMLR 195:4633–4656. Наиболее близкая концептуальная архитектура:
    отдельный регрессионный oracle и Lagrangian-управление.
    Собственная часть — формализация proof-награды, наблюдаемости, совместных
    действий и конечного запаса. Сам модульный принцип новизной не объявляется.

23. **Han, Zeng, Wang, Xiang, Zhang, 2023.**
    [Optimal Contextual Bandits with Knapsacks under Realizability via Regression Oracles](https://proceedings.mlr.press/v206/han23b.html).
    AISTATS, PMLR 206:5011–5035. Позволяет обсуждать общие классы reward/cost
    функций при realizability. Перспективно для отказа от произведения путей.
    Наш эмпирический ансамбль ещё не имеет требуемого oracle-свойства;
    это конкретная задача дальнейшей теории.

24. **Bernasconi, Castiglioni, Celli, 2025.**
    [No-Regret is not enough! Bandits with General Constraints through Adaptive Regret Minimization](https://proceedings.mlr.press/v267/bernasconi25a.html).
    ICML, PMLR 267:3877–3898. Слабая адаптивность primal и dual важна для
    общих ограничений. Это аргумент исследовать оба слоя при смене среды.
    Суб-линейное нарушение долгосрочных ограничений из этой работы не заменяет
    наш запрет любого превышения book/byte-лимита.

25. **Cheung, Li, 2025; arXiv v2 от 2 января 2026.**
    [Episodic Contextual Bandits with Knapsacks under Conversion Models](https://arxiv.org/abs/2507.06859v2).
    [DOI препринта](https://doi.org/10.48550/arXiv.2507.06859).
    Сочетает эпизодный запас и общую latent conversion-модель при изменении
    распределения контекстов. Перспектива — перенос знаний между эпизодами
    при явно проверенной стабильности механизма. Три ВМ и два E5 seed не
    устанавливают существование такой общей модели.

## Федеративное обучение и проверка политики

26. **Lai, Zhu, Madhyastha, Chowdhury, 2021.**
    [Oort: Efficient Federated Learning via Guided Participant Selection](https://www.usenix.org/conference/osdi21/presentation/lai).
    OSDI:19–35. Связывает системную доступность и time-to-accuracy.
    В OCP-FL нельзя перенести cherry-picking участников: roster фиксирован
    проверяемой жеребьёвкой. Заимствуются раздельная оценка системной и
    статистической полезности и необходимость реального FL-измерения.

27. **Nishio, Yonetani, 2019.**
    [Client Selection for Federated Learning with Heterogeneous Resources in Mobile Edge](https://arxiv.org/abs/1804.08333).
    IEEE ICC; исходный препринт 2018. FedCS управляет ресурсной неоднородностью
    через выбор клиентов. В нашей постановке переносится ресурсный учёт,
    но состав менять нельзя. Собственный вопрос — как обслужить уже выбранных
    участников и не подменить случайное участие скрытой фильтрацией принятий.

28. **Dudík, Langford, Li, 2011.**
    [Doubly Robust Policy Evaluation and Learning](https://arxiv.org/abs/1103.4601).
    ICML:1097–1104. Различает reward-модель и модель логирующей политики.
    Историческое детерминированное логирование Collector не даёт достаточной
    поддержки для произвольной новой политики. Здесь выполняются causal
    reconstruction и same-history forecast checks, а не выдуманная OPE.

## Собственная исследовательская задача

Содержательная новая гипотеза состоит в замене пространственной факторизации
наблюдаемой полной наградой совместного действия и временем полного покрытия,
с отдельным управлением остатком разрешений. Новые параметры — наблюдаемые
счётчики, объявленные shrinkage и memory-константы, веса prequential-экспертов,
ресурсные цены. Ненаблюдаемые корреляции и моменты переключения не вводятся.

Более сильная теория потребует одного из трёх путей: доказать tracking-regret
конкретного conditional reward/hazard-oracle; задать проверяемые условия
идентифицируемости и интерференции для более компактной модели; либо ослабить
универсальный comparator для ресурсно нестационарной среды. Результат локальных
опытов определяет практический смысл этих путей, но не заменяет доказательства.
