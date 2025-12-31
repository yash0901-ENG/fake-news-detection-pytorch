\# Fake News Detection with PyTorch (BiLSTM)



This project is a small experiment I built to understand how deep learning models can work with text data.

The goal is to classify news articles as \*fake\* or \*real\* based on their writing patterns.



Instead of focusing on fact-checking, this model learns statistical language patterns from labeled examples.



---



\## What this project does



\- Takes raw news text as input  

\- Cleans and preprocesses the text  

\- Converts words into numerical representations  

\- Feeds them into a Bidirectional LSTM neural network  

\- Outputs a probability of the article being fake or real  



---



\## Model overview



The architecture is simple but effective:



Embedding → Bidirectional LSTM → Dropout → Linear layer → Sigmoid output



I used a Bidirectional LSTM so the model can capture context from both the left and right side of each sentence.



---



\## Results



After tuning a few parameters, the model reached around \*\*89% accuracy\*\* on the test set.



This isn’t meant to be a perfect or production-ready system, but a learning-oriented implementation of an NLP classification pipeline.



---



\## How to run it



1\. Install the required libraries:



&nbsp;  pip install torch pandas scikit-learn



2\. Make sure `fake\_news.csv` and `fake\_news\_lstm.py` are in the same folder.



3\. Run the script:



&nbsp;  python fake\_news\_lstm.py



---



\## Design choices



\- I avoided using torchtext due to binary compatibility issues on Windows and built a simple vocabulary manually.

\- I added dropout after observing that the model was overfitting.

\- I increased the number of training epochs after seeing underfitting in early runs.



These choices were made based on observing training behavior and adjusting accordingly.



---



\## Limitations



\- The model does not verify facts — it only learns stylistic and statistical patterns.

\- It can fail on well-written fake news or on topics not represented in the training data.

\- Performance depends heavily on the dataset quality.



---



\## What I learned



\- How sequence models process language data

\- How preprocessing decisions affect model performance

\- How to debug deep learning environments and dependency issues

\- How small architectural and hyperparameter changes impact results



This project helped me understand the full pipeline — from raw data to a trained model — much better than just reading about it.



