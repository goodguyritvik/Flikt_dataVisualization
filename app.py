import streamlit as st
import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns
from generate_feedback import generate_feedback
from predictive_insights import df as insights_df, model, prophet_model, forecast

st.title("Customer Feedback Analysis Dashboard")

# Upload feedback data
uploaded_file = st.file_uploader("Upload feedback data (CSV)", type="csv")
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    st.info("Using default dataset.")
    df = pd.read_csv('customer_feedback_satisfaction.csv')

# Generate synthetic feedback
if st.button("Generate Synthetic Feedback"):
    sample_feedbacks = []
    for i in range(10):
        row = df.iloc[i]
        feedback = generate_feedback(row)
        sample_feedbacks.append(feedback)
    st.write("Sample Synthetic Feedbacks:")
    for fb in sample_feedbacks:
        st.write(fb)

# Sentiment Analysis
st.header("Sentiment Analysis")
if 'feedback' not in df.columns:
    st.warning("No 'feedback' column found. Generating synthetic feedback for analysis.")
    df['feedback'] = df.apply(lambda row: generate_feedback(row), axis=1)

df['sentiment'] = df['feedback'].apply(lambda x: TextBlob(x).sentiment.polarity)
st.write("Average Sentiment:", df['sentiment'].mean())
fig_sent, ax_sent = plt.subplots()
ax_sent.hist(df['sentiment'], bins=20, alpha=0.7)
ax_sent.set_title("Sentiment Polarity Distribution")
ax_sent.set_xlabel("Sentiment Polarity")
ax_sent.set_ylabel("Frequency")
st.pyplot(fig_sent)

# Text Summaries (Simple extractive summarizer)
st.header("Text Summaries")
def simple_summary(text, num_sentences=2):
    sentences = text.split('.')
    return '. '.join(sentences[:num_sentences]) + '.'

if st.button("Generate Summaries"):
    summaries = df['feedback'].head(5).apply(simple_summary)
    for i, summary in enumerate(summaries):
        st.write(f"Summary {i+1}: {summary}")

# Visualize Insights
st.header("Visualize Insights")
# Satisfaction Distribution
fig, ax = plt.subplots()
sns.countplot(data=df, x='FeedbackScore', ax=ax)
st.pyplot(fig)

# Trends from Predictive Insights
st.subheader("Satisfaction Trends Forecast")
fig2, ax2 = plt.subplots()
ax2.plot(forecast['ds'], forecast['yhat'])
ax2.set_title("Forecasted Satisfaction Score")
st.pyplot(fig2)

# Issue Breakdowns
st.subheader("Issue Breakdowns")
low_satisfaction = df[df['FeedbackScore'] == 'Low']
fig3, ax3 = plt.subplots()
low_satisfaction[['ProductQuality', 'ServiceQuality']].mean().plot(kind='bar', ax=ax3)
st.pyplot(fig3)
