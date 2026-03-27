import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
from wordcloud import WordCloud
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer


try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

st.set_page_config(page_title="GATEWAYS-2025 Dashboard", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv('C5-FestDataset - fest_dataset.csv')
    df['Feedback on Fest'] = df['Feedback on Fest'].astype(str).str.strip()
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset not found. Please ensure 'C5-FestDataset - fest_dataset.csv' is in the folder.")
    st.stop()

def get_sentiment_vader(text):
    text_lower = text.lower()
    sid = SentimentIntensityAnalyzer()
    score = sid.polarity_scores(text)['compound']
    
    neg_keywords = ['improvement', 'needs', 'bad', 'poor', 'slow', 'waste', 'not good']
    
    if any(word in text_lower for word in neg_keywords):
        if score > 0.5: 
            return 'Positive'
        return 'Negative'

    if score >= 0.4: 
        return 'Positive'
    elif score <= 0.0: #
        return 'Negative'
    else:
        return 'Neutral'

df['Sentiment'] = df['Feedback on Fest'].apply(get_sentiment_vader)

st.title("GATEWAYS-2025 Insights")
st.write("Data-driven analysis of national-level fest participation and feedback.")

tab1, tab2, tab3 = st.tabs(["Overview", "State-wise Analysis", "Feedback Analysis"])

# TAB 1: OVERVIEW
with tab1:
    st.header("Participation Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Participants", len(df))
    col2.metric("Total Revenue", f"INR {df['Amount Paid'].sum()}")
    col3.metric("Average Rating", round(df['Rating'].mean(), 2))

    st.write("---")
    st.subheader("Interactive Participation Filter")
    filter_option = st.selectbox("Select attribute:", ["Event Name", "College", "State", "Event Type"])

    fig, ax = plt.subplots(figsize=(7, 4))
    data_to_plot = df[filter_option].value_counts().head(10) if filter_option == "College" else df[filter_option].value_counts()
    
    sns.barplot(x=data_to_plot.index, y=data_to_plot.values, ax=ax, color="royalblue")
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.tight_layout()
    
    _, mid_col, _ = st.columns([1, 2, 1])
    with mid_col:
        st.pyplot(fig)

# TAB 2: STATE-WISE ANALYSIS
with tab2:
    st.header("Geographic Participation Analysis")
    state_counts = df['State'].value_counts().reset_index()
    state_counts.columns = ['State', 'Participants']

    try:
        india_map = gpd.read_file("Indian_States.shp")
        shp_col = 'st_nm' if 'st_nm' in india_map.columns else india_map.columns[0]
        india_map[shp_col] = india_map[shp_col].str.title().str.strip()
        state_counts['State'] = state_counts['State'].str.title().str.strip()

        merged = india_map.set_index(shp_col).join(state_counts.set_index('State'))
        merged['Participants'] = merged['Participants'].fillna(0)

        fig_map, ax_map = plt.subplots(figsize=(7, 8))
        merged.plot(column='Participants', cmap='Reds', linewidth=0.5, ax=ax_map, edgecolor='0.2', legend=True)
        ax_map.axis('off')
        
        _, mid_col_map, _ = st.columns([1, 2, 1])
        with mid_col_map:
            st.pyplot(fig_map)
    except Exception as e:
        st.error(f"Error loading map: {e}")

    st.dataframe(state_counts, use_container_width=True)

# TAB 3: FEEDBACK ANALYSIS
with tab3:
    st.header("Feedback Sentiment & Themes")

    col_top1, col_top2 = st.columns(2)
    with col_top1:
        st.subheader("Rating Distribution")
        fig_rate, ax_rate = plt.subplots(figsize=(5, 3))
        df['Rating'].value_counts().sort_index().plot(kind='bar', color='forestgreen', ax=ax_rate)
        plt.tight_layout()
        st.pyplot(fig_rate)

    with col_top2:
        st.subheader("Sentiment Distribution")
        sentiment_counts = df['Sentiment'].value_counts()
        fig_pie, ax_pie = plt.subplots(figsize=(5, 3))
        color_map = {'Positive': '#2ecc71', 'Neutral': '#95a5a6', 'Negative': '#e74c3c'}
        current_colors = [color_map[label] for label in sentiment_counts.index]
        
        ax_pie.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', 
                   startangle=140, colors=current_colors)
        ax_pie.axis('equal') 
        plt.tight_layout()
        st.pyplot(fig_pie)

    st.write("---")
    st.subheader("Feedback WordClouds")
    col_wc1, col_wc2 = st.columns(2)

    with col_wc1:
        st.markdown("**Positive WordCloud**")
        pos_df = df[df['Sentiment'] == 'Positive']
        if not pos_df.empty:
            pos_text = " ".join(pos_df['Feedback on Fest'])
            wc_pos = WordCloud(width=400, height=300, background_color='white', colormap='Greens').generate(pos_text)
            fig_pos, ax_pos = plt.subplots()
            ax_pos.imshow(wc_pos, interpolation='bilinear'); ax_pos.axis('off')
            st.pyplot(fig_pos)
        else: st.info("No positive feedback detected.")

    with col_wc2:
        st.markdown("**Negative & Neutral WordCloud**")
        neg_df = df[df['Sentiment'].isin(['Negative', 'Neutral'])]
        if not neg_df.empty:
            neg_text = " ".join(neg_df['Feedback on Fest'])
            wc_neg = WordCloud(width=400, height=300, background_color='white', colormap='Reds').generate(neg_text)
            fig_neg, ax_neg = plt.subplots()
            ax_neg.imshow(wc_neg, interpolation='bilinear'); ax_neg.axis('off')
            st.pyplot(fig_neg)
        else: st.info("No negative/neutral feedback detected.")

    st.write("---")
    st.subheader("Raw Feedback Data")
    selected_sent = st.multiselect("Filter by Sentiment:", ["Positive", "Neutral", "Negative"], default=["Positive", "Neutral", "Negative"])
    filtered_data = df[df['Sentiment'].isin(selected_sent)]
    st.dataframe(filtered_data[['Student Name', 'Feedback on Fest', 'Sentiment', 'Rating']].head(20), use_container_width=True)

