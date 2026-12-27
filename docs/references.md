# Literature shortlist: citation check

These are verified bibliographic records for the five candidate papers in the
project plan. The papers do not all evaluate on the same dataset or use the
same split protocol, so their reported numbers should not be presented as a
direct leaderboard against our UCI-HAR experiments.

1. **Hammerla, N. Y., Halloran, S., & Plötz, T. (2016).** Deep, Convolutional,
   and Recurrent Models for Human Activity Recognition Using Wearables.
   *Proceedings of the Twenty-Fifth International Joint Conference on
   Artificial Intelligence (IJCAI-16)*, 1533–1539.
   [IJCAI paper page and PDF](https://ijcai.org/proceedings/2016/220).
   The study compares deep, convolutional, and recurrent approaches across
   three wearable-sensor datasets and emphasizes hyperparameter sensitivity.

2. **Ordóñez, F. J., & Roggen, D. (2016).** Deep Convolutional and LSTM
   Recurrent Neural Networks for Multimodal Wearable Activity Recognition.
   *Sensors, 16*(1), 115. [https://doi.org/10.3390/s16010115](https://doi.org/10.3390/s16010115).
   This is the DeepConvLSTM paper. Its evaluated datasets and protocol differ
   from UCI-HAR's official subject-wise split.

3. **Ignatov, A. (2018).** Real-time human activity recognition from
   accelerometer data using Convolutional Neural Networks. *Applied Soft
   Computing, 62*, 915–922.
   [https://doi.org/10.1016/j.asoc.2017.09.027](https://doi.org/10.1016/j.asoc.2017.09.027).
   The paper combines CNN features with statistical features and evaluates on
   WISDM and UCI accelerometer datasets. A raw-signal CNN alone is therefore
   a simplified reproduction, not an exact reproduction.

4. **Murahari, V. S., & Plötz, T. (2018).** On Attention Models for Human
   Activity Recognition. *Proceedings of the ACM International Symposium on
   Wearable Computers (ISWC '18)*, 100–103.
   [https://doi.org/10.1145/3267242.3267287](https://doi.org/10.1145/3267242.3267287).
   An associated preprint is available at
   [arXiv:1805.07648](https://arxiv.org/abs/1805.07648). Check the paper's
   exact attention formulation before describing it as attention added to
   DeepConvLSTM.

5. **Dirgová Luptáková, I., Kubovčík, M., & Pospíchal, J. (2022).** Wearable
   Sensor-Based Human Activity Recognition with Transformer Model. *Sensors,
   22*(5), 1911. [https://doi.org/10.3390/s22051911](https://doi.org/10.3390/s22051911).
   This paper evaluates its Transformer adaptation on KU-HAR, not UCI-HAR.
   Its published accuracy is consequently context, not a directly comparable
   UCI-HAR result.

## Dataset record

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human
Activity Recognition Using Smartphones*. UCI Machine Learning Repository.
[https://doi.org/10.24432/C54S4K](https://doi.org/10.24432/C54S4K).

Kwapisz, J. R., Weiss, G. M., & Moore, S. A. (2011). Activity recognition
using cell phone accelerometers. *SIGKDD Explorations, 12*(2), 74–82.
[https://doi.org/10.1145/1964897.1964918](https://doi.org/10.1145/1964897.1964918).
The raw WISDM Activity v1.1 file and dataset information are available from
the [WISDM lab](https://www.cis.fordham.edu/wisdm/dataset.php).

Reiss, A., & Stricker, D. (2012). Introducing a new benchmarked dataset for
activity monitoring. *Proceedings of the 2012 16th International Symposium on
Wearable Computers*, 108–109.
[https://doi.org/10.1109/ISWC.2012.13](https://doi.org/10.1109/ISWC.2012.13).
PAMAP2 dataset record:
[UCI Machine Learning Repository, DOI 10.24432/C5NW2H](https://doi.org/10.24432/C5NW2H).

The official UCI-HAR release includes 128-sample, 50%-overlap windows and
separate train/test subjects. This project keeps that official test split and
holds out validation subjects only from the official training partition.
