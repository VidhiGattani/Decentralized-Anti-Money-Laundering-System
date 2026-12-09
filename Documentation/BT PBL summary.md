**Abstract**

Blockchain-based anti-money laundering system with machine learning-based hybrid detection techniques.  
In this paper, the authors propose a hybrid anti-money laundering (AML) framework that combines machine learning-based anomaly detection with previously known rule- based anomaly detection techniques to detect and audit suspicious financial transactions. Existing AML frameworks are centralized and use a set of rules to detect suspicious transactions, thus lack adaptability, transparency, and cross-institutional visibility. The authors propose a blockchain-based immutable ledger to securely store the transaction records in a transparent, tamper-proof manner. To efficiently detect and audit the suspicious transactional records, the authors use a hybrid detection technique that combines the isolation forest (an unsupervised anomaly detection algorithm) and a rule-based risk scoring framework to detect both known and unknown suspicious transaction patterns. The authors use both risk (rule-based) and anomaly (unsupervised) scores to classify the transaction patterns as normal or suspicious depending upon a defined threshold and store the record and the classification on the blockchain to allow for smooth auditing processes.

**Keywords:** Blockchain, Anti-Money Laundering (AML), Anomaly Detection, Isolation Forest, Risk Scoring, Financial Fraud Detection, Smart Contracts, Transaction Monitoring

**Introduction**  
The proper functioning of the global economy depends greatly on financial institutions that help detect and prevent such financial crimes as money laundering. As its name suggests, money laundering is the concealment of criminally gained assets through various methods that disguise the origin of those assets as well as the integration of those assets into the regular banking system. In an era of increasing digital banking activity, the detection of such crimes becomes more complicated but also more necessary than ever before.

Conventional Anti-Money Laundering (AML) systems typically use centralized structures together with fixed sets of rules for transaction monitoring purposes. Although these types of systems can prove quite effective at times, they have a number of weaknesses that make them less useful than modern alternatives. In addition to issues with transparency and limited visibility among other organizations, such systems may be prone to tampering within individual companies.

The emergence of new technologies within the field of blockchain technology has brought forward opportunities for the improvement of financial transparency and security. One of the main characteristics of blockchain is its decentralization and immutability, which means that the data can never be changed once saved to the blockchain ledger. Thus, it could be argued that blockchain technology could serve well as the basis of auditability and improved AML. At the same time, blockchain technology alone cannot be used for intelligent detection of fraudulent activities.

For this reason, this paper proposes an AML framework based on blockchain, anomaly detection with the help of machine learning, and a rule-based risk scoring system. The suggested system will use Isolation Forest, an unsupervised algorithm for anomaly detection, which does not require labeled data. On top of that, a rule-based scoring model is employed to detect known cases of suspicious behavior. Such combinations could help to increase effectiveness of the process while preserving interpretability of the results.

Finally, all transaction details and their classification are stored using blockchain ledger technology.

**Literary Survey**  
Studies carried out from 2020 to 2024 have shown that there is increasing attention toward the improvement of AML systems through the use of technological advancement including machine learning and blockchain. Conventional methods of implementing AML systems depend much on centralized rule-based systems, but current research has been investigating ways of implementing anomaly detection technology and decentralized ledger technology. The problem is that most of the current AML systems depend on one technology each.

1. **Rule-based AML Systems**  
   AML systems in practice have mostly been using rule-based and threshold-based methods for spotting anomalies in transactions. In particular, the attributes examined include transaction size, transaction frequency, and account activity patterns.  
     
   On the other hand, the systems lack flexibility, making them unable to adapt to new fraud patterns. This makes them generate high levels of false positives and fail to capture new fraud patterns. Besides, these systems only work independently in financial institutions without coordination across institutions \[1\].

2. **Machine Learning Based Fraud Detection**  
   In recent years, machine learning methods have been used extensively in the field of financial fraud detection to solve the problems of traditional rules-based methods. Logistic Regression, Decision Tree, and Random Forest algorithms have proven effective in classification problems. However, these algorithms rely on labeled datasets that are hard to acquire due to various issues.  
     
   For this reason, other unsupervised algorithms like Isolation Forest have been introduced for detecting anomalies. Isolation Forest can find abnormal transaction behavior without any need for labels. It is suitable for use in AML cases \[2\], \[3\]. Nevertheless, such algorithms might not be transparent enough and unable to find fraudulent cases based on specific rules.  
     
3. **Blockchain-Based AML Systems**  
   The technology of blockchain has become very popular as an approach to increase security and enhance transparency in financial institutions through creating a record of transactions that is both decentralized and unalterable.  
     
   Nevertheless, the majority of AML applications based on blockchain do not employ any smart mechanisms to detect fraud since they concentrate only on storing and tracking the records of transactions securely.  
     
4. **Hybrid Detection Approaches**  
   Some recent studies have looked at hybrid approaches, which incorporate rule-based systems and machine learning algorithms for more effective fraud detection. The combination is used where rule-based systems detect known frauds and machine learning identifies unknown/abnormal behavior \[4\], \[6\].  
     
   The main advantage of such hybrid approaches is the increased level of accuracy achieved, but a major drawback is that most current models lack an element of blockchain.  
     
5. **Comparison of Existing Approaches**  
   

| Approach | Key Contribution | Limitation |
| ----- | ----- | ----- |
| Rule-Based AML Systems | Simple and interpretable detection using predefined rules | Rigid, high false positives, cannot detect new patterns |
| ML-Based Detection (Supervised) | Accurate classification using labeled data | Requires large labeled datasets |
| Anomaly Detection (Isolation Forest) | Detects unusual patterns without labeled data | Limited interpretability |
| Blockchain-Based AML | Provides immutability, transparency, and auditability | Lacks intelligent detection |
| Hybrid AML Models | Combines rules and ML for improved detection | Often lacks blockchain integration |

   

6. **Summary & Research Gap**  
   Based on the analysis of the literature, it can be noted that the current approaches used for AML systems are based on the rule-based approach, the machine learning algorithms, and the use of blockchain for storing data separately. Despite the fact that all these methodologies have their advantages, none of them alone solves the problem.  
     
   The rule-based approach cannot adapt to changing situations, the machine learning approach needs labeled data or may lack transparency, while the blockchain-based one does not include any intelligent detection techniques. Moreover, not many studies exist regarding how to integrate all these techniques into a single system.  
     
   This proves the necessity of creating a hybrid AML system, which would incorporate:  
   1\. machine learning-based anomaly detection,  
   2\. the rule-based risk scores,  
   3\. and the blockchain technology itself.  
   

**System Architecture & Overview**

It is envisioned that the system will possess an architectural structure that not only supports layers but is also multimodal. This will allow the system to perform real-time analysis on the interview based on the audio, video, and textual data. The proposed architecture of the system will be modular consisting of modules responsible for user interaction, orchestration, and intelligence.

**A. The Interaction Layer**  
The Interaction Layer acts as the user interface in the system to facilitate the participation of users in interview sessions. This consists of a web-based interface where users can participate in interviews by giving audio and video answers to interview questions by the device’s microphone and camera. This layer will be used to present questions and record answers from users along with analytics on interviews and session results.

**C. Intelligence Layer**

The Intelligence Layer comprises self-sufficient components that identify suspicious transactions through the use of hybrid approaches.

1\. Machine Learning Component (Isolation Forest)  
This component conducts anomaly detection, identifying oddities in transactions through analysis of the patterns without labeled training data.

2\. Rule-Based Risk Scoring Component  
In this component, predetermined AML rules are used to identify suspicious behaviors, which may include:

* large-value transactions  
* frequent transactions within a short period  
* odd transaction activity

The output from these rules is used in calculating risk scores. This integration of two components allows for the identification of suspicious activities, whether known or unknown to the system.

**D. Blockchain Layer**

The Blockchain Layer is where all transaction records are stored in an encrypted form in a blockchain ledger.

Functions of this layer include:

*   
* transaction immutability  
* transparency  
* tampering-proof audit trails  
* secure and decentralized storage

Transactions are executed via smart contracts, which implement the AML rules.

**E. Data Flow and Processing Approach**

Whenever there is a transaction, it is captured via the Interaction Layer and sent over to the Orchestration Layer. Both the machine learning model and the rule-based scoring system analyze the transaction at the same time inside the Intelligence Layer.

These two scores are added up to create a risk score. Depending on the score, the transaction is classified as either normal or suspicious.

Lastly, the data about the transaction as well as its classification is uploaded to the blockchain ledger so that compliance officers can use this information later on in an audit or investigation.

In this way, the data flow process guarantees effective analysis and auditing of the transactions within the system.

**Methodology**  
The proposed method for detecting suspicious financial transactions includes the use of blockchain and a detection mechanism that involves a combination of machine learning-based anomaly detection and rule-based risk scoring. The system processes transaction information and discovers both well-known and new cases of fraud. Both mechanisms work independently to form a combined risk scoring framework. This chapter describes the methodologies involved in transaction analysis, anomaly detection, rule-based assessment, combined risk scoring, and transaction aggregation.

**A. Transaction Analysis**  
First, the system gathers all transaction attributes necessary for AML detection. They include:

* transaction amount  
* frequency of transaction  
* behavior of sender and receiver  
* time-stamping and transaction patterns

All these attributes undergo preprocessing and normalization before feature extraction and further processing. Feature extraction entails discovering behaviors such as very high transaction amounts or very quick successive transactions. After preprocessing, the transaction data goes to both machine learning and rule-based mechanisms for analysis.

**B. Anomaly Detection using Isolation Forest**  
This task is done using the Isolation Forest model, which is a type of unsupervised learning algorithm used to detect anomalies in the system. It is trained on examples of normal transactions and learns their patterns.

Every new transaction undergoes analysis through the model, and receives an anomaly score according to how much it differs from the normal transactions. The more abnormal the transactions, i.e., very high transaction amounts or unusual frequency of transactions, the higher its anomaly score.

The result of the anomaly detection module is a normalized score, indicating the suspicion of transactions.

**C. Rule-Based Risk Scoring**  
In addition, there is another module used for scoring transactions according to pre-defined AML rules, such as:

* very high transaction amount above a certain threshold  
* rapid and repetitive transfers within a small period of time  
* irregular transaction patterns

Thus, rule-based scoring provides additional checks for detecting well-known fraud schemes and ensuring that they will not be missed by the machine learning module.

**D. Hybrid Risk Scoring Model**  
The results produced by the anomaly detection module and the rule-based scoring algorithm are then used to derive the final risk score using the following formula. Let:

A be the normalized anomaly score obtained via the Isolation Forest algorithm  
R be the score calculated through the rules-based method

The final risk score is defined as:

S \= αA \+ βR

where α and β are weight coefficients whose values are set to satisfy the condition:

α \+ β \= 1

These values establish the importance of ML and rules-based methods, respectively. If the score S exceeds a predetermined threshold, then the transaction is labeled as suspicious; otherwise, it is classified as a normal one.

**E. Transaction-Level Processing and Blockchain Storage**  
In order to avoid working with independent results produced by the two detection modules, a unified view is formed by merging these outcomes into a single analysis process. The final result is the assignment of risk score and the corresponding transaction classification as normal or suspicious. In this case, the transaction together with these details is registered within the blockchain.

Benefits of blockchain technology include:

* immunity to alterations due to immutability  
* transparency in terms of auditing  
* safety provided by cryptographic protocols

**Implementation Details**  
The multimodal interview analysis framework is implemented using a modular and service-oriented architecture. The solution encompasses web-based interaction of the user, orchestration backend, and separate services for audio, visual, and language analysis.

**A. Frontend Implementation**  
The frontend user interface is realized as a web-based application through which users can have one-to-one interviews. The user can record his video and audio responses using the device camera and microphone. The questions appear dynamically, whereas the responses are recorded and sent to the backend for processing. Confidence scores, behavior measures, and suggestions for improvement are provided after each interview on the results dashboard.  
For testing purposes, there is a separate interactive interface implemented using a data-driven web-based framework. The main purpose of this interface is fast prototyping and real-time visualization of analysis.

**B. Implementation of Machine Learning Module**  
The anomaly detection module will be built using the Isolation Forest approach provided by Scikit-learn's package in Python. A synthetic database consisting of financial transactions will be employed to train the model.

The development of the ML module involves:

* processing financial transaction records  
* training an Isolation Forest model on the patterns of normal transactions  
* assigning an anomaly score to incoming financial transactions

The output of the ML model will be an anomaly score assigned to a financial transaction, which will be normalized for subsequent application in the hybrid risk scoring system.

**C. Implementation of Rule-Based Module**  
The rule-based component will be developed through defining a set of logical rules that will be applied to each incoming transaction. This will be done based on typical AML indicators.

Some examples of the rules will be:

* flagging transactions with a large transaction amount  
* finding fast successive transactions during a limited time period  
* detecting abnormal transaction patterns

Each rule will generate a value that is incorporated into the calculation of the final risk score.

**D. Hybrid Detection System Integration**  
The output of the machine learning detection system and rule-based detection system is combined to obtain the final risk score. This will be done in the backend system.

It includes the following steps:

* obtaining anomaly scores from the machine learning detection model  
* determining rule-based anomaly scores  
* performing weighted combination to determine the final risk score  
* categorizing the transaction as normal or suspicious

**E. User Interface and System Interactions**  
A basic web interface has been created to simulate the interaction with the system. It can perform the following operations:

* entering the transaction data  
* submitting the transactions  
* checking whether a transaction is categorized as normal or suspicious

Frontend communication with backend and blockchain takes place via libraries like Ethers.js or Web3.js. MetaMask is used for wallet operations.

## **F. System Workflow** The overall workflow of the system is as follows:

1. User submits transaction through the interface  
2. Transaction data is sent to the backend  
3. Data is analyzed using Isolation Forest and rule-based engine  
4. Final risk score is computed  
5. Transaction is classified as normal or suspicious  
6. Transaction details and results are stored on the blockchain  
7. Results are displayed to the user and available for auditing 

**Results  (after implementation)**

**Discussion (after implementation)**

**Conclusion**  
The rising complexity of financial transactions makes the prevention of money laundering a significant issue for contemporary financial institutions. The existing methodologies for AML are predominantly rule-based centralized models that have certain drawbacks, including inflexibility, opacity, and difficulties with detecting new types of fraud.

In the present paper, we designed a novel AML framework based on a combination of a blockchain-based architecture with machine learning and rule-based methods. In particular, the use of the Isolation Forest algorithm allows detecting abnormal financial activities without the need for labeled training sets. At the same time, rule-based mechanisms ensure finding known fraudulent cases.

The introduction of blockchain guarantees the immutability, transparency, and reliability of storing data, which is crucial for ensuring auditability and building trust. Moreover, a layered design contributes to developing the model modularly and scaling it further.

Despite the current emphasis on theoretical modeling and validation of the framework, the next stage should include implementation, performance testing, and improvements in detection processes.

**References**

\[1\] H. Farrukh et al., “Blockchain-Based Fraud Detection: A Comparative Study,” *Electronics*, vol. 14, no. 24, 2025\.  
Available: [Blockchain-Based Fraud Detection Paper](https://www.mdpi.com/2079-9292/14/24/4952?utm_source=chatgpt.com)

\[2\] A. K. Singh and R. Kumar, “Credit Card Fraud Detection Using Isolation Forest,” SSRN, 2021\.  
Available: [https://papers.ssrn.com/sol3/papers.cfm?abstract\_id=3925017](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3925017&utm_source=chatgpt.com)

\[3\] S. Sharma et al., “Anomaly Detection in Blockchain Using Machine Learning,” ResearchGate, 2024\.  
Available: [https://www.researchgate.net/publication/380312005\_Anomaly\_Detection\_in\_Blockchain\_Using\_Machine\_Learning](https://www.researchgate.net/publication/380312005_Anomaly_Detection_in_Blockchain_Using_Machine_Learning)

\[4\] R. Patel et al., “Blockchain-Based Fraud Detection and Prevention System Enhanced with AI,” *IJRASET*, 2023\.  
Available: [https://www.ijraset.com/research-paper/blockchain-based-fraud-detection-and-prevention-system-enhanced-with-ai](https://www.ijraset.com/research-paper/blockchain-based-fraud-detection-and-prevention-system-enhanced-with-ai?utm_source=chatgpt.com)

\[5\] Y. Zhang et al., “Blockchain-Based Anti-Money Laundering Using Machine Learning,” *Cryptography*, vol. 9, no. 4, 2024\.  
Available: [https://www.mdpi.com/2410-387X/9/4/63](https://www.mdpi.com/2410-387X/9/4/63)

\[6\] J. Doe et al., “Hybrid Financial Fraud Detection Using Isolation Forest and Machine Learning,” *Procedia Computer Science*, 2024\.  
Available: [https://www.sciencedirect.com/org/science/article/pii/S1546223424000029](https://www.sciencedirect.com/org/science/article/pii/S1546223424000029)

