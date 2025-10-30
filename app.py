import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter, defaultdict
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.util import ngrams
from textblob import TextBlob
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import re
import io
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Download required NLTK data
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    try:
        nltk.data.find('taggers/averaged_perceptron_tagger')
    except LookupError:
        nltk.download('averaged_perceptron_tagger')

download_nltk_data()

# Page configuration
st.set_page_config(
    page_title="Cultural Shift Analyzer",
    page_icon="📚",
    layout="wide"
)

# Title and description
st.title("📚 Cultural Shifts in Language Use Analyzer")
st.markdown("""
Analyze how language evolves over time in book corpora. Upload texts with temporal metadata 
to explore n-gram trends, topic evolution, sentiment shifts, and cultural patterns.
""")

# Initialize session state
if 'corpus_data' not in st.session_state:
    st.session_state.corpus_data = []
if 'processed' not in st.session_state:
    st.session_state.processed = False

# Sidebar for data upload
st.sidebar.header("📁 Data Upload")

upload_method = st.sidebar.radio("Choose upload method:", ["Manual Entry", "Sample Data"])

if upload_method == "Sample Data":
    if st.sidebar.button("Load Sample Corpus"):
        # Create sample data representing different time periods
        sample_texts = [
            {
                "year": 1850,
                "text": "The gentleman walked through the cobblestone streets, greeting his acquaintances with courtesy and respect. Society demanded proper comportment and adherence to tradition.",
                "genre": "Fiction",
                "title": "Victorian Era Novel"
            },
            {
                "year": 1920,
                "text": "The modern woman embraced new freedoms, driving automobiles and participating in political discourse. The Great War had changed society forever.",
                "genre": "Fiction",
                "title": "Post-War Literature"
            },
            {
                "year": 1960,
                "text": "Revolutionary ideas spread through universities and streets. Youth challenged establishment values, seeking peace, equality, and civil rights for all people.",
                "genre": "Non-Fiction",
                "title": "Cultural Revolution Essay"
            },
            {
                "year": 2000,
                "text": "The internet connected people globally, creating digital communities and new forms of communication. Technology transformed how we work, learn, and interact.",
                "genre": "Non-Fiction",
                "title": "Digital Age Analysis"
            },
            {
                "year": 2020,
                "text": "Social media platforms shaped public discourse while artificial intelligence and machine learning revolutionized industries. Remote work became normalized during global challenges.",
                "genre": "Technology",
                "title": "Contemporary Tech Report"
            }
        ]
        st.session_state.corpus_data = sample_texts
        st.session_state.processed = False
        st.sidebar.success(f"Loaded {len(sample_texts)} sample texts!")

else:
    with st.sidebar.form("text_upload_form"):
        title = st.text_input("Title/Source")
        year = st.number_input("Publication Year", min_value=1500, max_value=2025, value=2000)
        genre = st.text_input("Genre (optional)")
        text = st.text_area("Text Content", height=200)
        
        if st.form_submit_button("Add to Corpus"):
            if title and text and year:
                st.session_state.corpus_data.append({
                    "title": title,
                    "year": year,
                    "genre": genre if genre else "Unknown",
                    "text": text
                })
                st.session_state.processed = False
                st.sidebar.success(f"Added: {title}")
            else:
                st.sidebar.error("Please fill in title, year, and text")

# Display current corpus
if st.session_state.corpus_data:
    st.sidebar.markdown(f"**Current Corpus: {len(st.session_state.corpus_data)} texts**")
    if st.sidebar.button("Clear All Data"):
        st.session_state.corpus_data = []
        st.session_state.processed = False
        st.rerun()

# Main content
if not st.session_state.corpus_data:
    st.info("👈 Start by uploading texts or loading sample data from the sidebar")
else:
    # Create DataFrame from corpus
    df = pd.DataFrame(st.session_state.corpus_data)
    df = df.sort_values('year')
    
    # Overview section
    st.header("📊 Corpus Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Texts", len(df))
    with col2:
        st.metric("Year Range", f"{df['year'].min()} - {df['year'].max()}")
    with col3:
        st.metric("Genres", df['genre'].nunique())
    with col4:
        total_words = df['text'].apply(lambda x: len(word_tokenize(x))).sum()
        st.metric("Total Words", f"{total_words:,}")
    
    # Display corpus table
    with st.expander("View Corpus Details"):
        display_df = df.copy()
        display_df['text_preview'] = display_df['text'].apply(lambda x: x[:100] + "..." if len(x) > 100 else x)
        st.dataframe(display_df[['year', 'title', 'genre', 'text_preview']], use_container_width=True)
    
    # Analysis tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🔤 N-gram Analysis", 
        "🔗 Word Co-occurrence", 
        "📈 Topic Modeling",
        "😊 Sentiment Analysis",
        "☁️ Word Clouds",
        "📤 Export Data"
    ])
    
    # Tab 1: N-gram Analysis
    with tab1:
        st.subheader("N-gram Frequency Analysis Over Time")
        st.markdown("Track how specific words and phrases change in frequency across different time periods.")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            ngram_size = st.selectbox("N-gram size", [1, 2, 3], format_func=lambda x: f"{x}-gram")
            top_n = st.slider("Number of top n-grams", 5, 30, 10)
            remove_stops = st.checkbox("Remove stopwords", value=True)
        
        # Process n-grams
        stop_words = set(stopwords.words('english')) if remove_stops else set()
        
        ngram_data = []
        for _, row in df.iterrows():
            tokens = word_tokenize(row['text'].lower())
            tokens = [t for t in tokens if t.isalnum()]
            if remove_stops:
                tokens = [t for t in tokens if t not in stop_words]
            
            text_ngrams = list(ngrams(tokens, ngram_size))
            ngram_counts = Counter(text_ngrams)
            
            for ng, count in ngram_counts.items():
                ngram_data.append({
                    'year': row['year'],
                    'ngram': ' '.join(ng),
                    'count': count,
                    'genre': row['genre']
                })
        
        ngram_df = pd.DataFrame(ngram_data)
        
        if not ngram_df.empty:
            # Get top n-grams overall
            top_ngrams = ngram_df.groupby('ngram')['count'].sum().nlargest(top_n).index.tolist()
            
            # Filter for top n-grams
            filtered_ngram_df = ngram_df[ngram_df['ngram'].isin(top_ngrams)]
            
            # Aggregate by year
            trend_df = filtered_ngram_df.groupby(['year', 'ngram'])['count'].sum().reset_index()
            
            # Create interactive line chart
            fig = px.line(trend_df, x='year', y='count', color='ngram',
                         title=f'Top {top_n} {ngram_size}-grams Over Time',
                         labels={'count': 'Frequency', 'year': 'Year', 'ngram': 'N-gram'},
                         markers=True)
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show detailed table
            with st.expander("View Detailed N-gram Data"):
                pivot_table = trend_df.pivot(index='ngram', columns='year', values='count').fillna(0)
                st.dataframe(pivot_table, use_container_width=True)
        else:
            st.warning("No n-grams found. Try adjusting your filters.")
    
    # Tab 2: Word Co-occurrence
    with tab2:
        st.subheader("Word Co-occurrence Analysis")
        st.markdown("Discover how words appear together and how these associations change over time.")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            target_word = st.text_input("Enter target word to analyze", "society").lower()
            window_size = st.slider("Context window", 2, 10, 5)
            top_cooc = st.slider("Top co-occurring words", 5, 20, 10)
        
        # Calculate co-occurrences
        cooccurrence_data = defaultdict(lambda: defaultdict(int))
        
        for _, row in df.iterrows():
            tokens = word_tokenize(row['text'].lower())
            tokens = [t for t in tokens if t.isalnum()]
            
            for i, token in enumerate(tokens):
                if token == target_word:
                    start = max(0, i - window_size)
                    end = min(len(tokens), i + window_size + 1)
                    context = tokens[start:i] + tokens[i+1:end]
                    
                    for ctx_word in context:
                        if ctx_word != target_word and ctx_word not in stopwords.words('english'):
                            cooccurrence_data[row['year']][ctx_word] += 1
        
        if cooccurrence_data:
            # Create visualization
            all_cooc_words = set()
            for year_data in cooccurrence_data.values():
                all_cooc_words.update(list(Counter(year_data).most_common(top_cooc)))
            
            cooc_matrix = []
            for year in sorted(cooccurrence_data.keys()):
                for word, count in Counter(cooccurrence_data[year]).most_common(top_cooc):
                    cooc_matrix.append({
                        'year': year,
                        'word': word,
                        'count': count
                    })
            
            cooc_df = pd.DataFrame(cooc_matrix)
            
            if not cooc_df.empty:
                fig = px.bar(cooc_df, x='word', y='count', color='year',
                            title=f'Top Words Co-occurring with "{target_word}" by Year',
                            labels={'count': 'Co-occurrence Count', 'word': 'Word'},
                            barmode='group')
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
                
                # Heatmap
                pivot_cooc = cooc_df.pivot_table(index='word', columns='year', values='count', fill_value=0)
                if not pivot_cooc.empty:
                    fig_heat = px.imshow(pivot_cooc, 
                                        title=f'Co-occurrence Heatmap for "{target_word}"',
                                        labels=dict(x="Year", y="Co-occurring Word", color="Count"),
                                        aspect="auto")
                    st.plotly_chart(fig_heat, use_container_width=True)
            else:
                st.warning(f'No co-occurrences found for "{target_word}"')
        else:
            st.info(f'Word "{target_word}" not found in corpus. Try a different word.')
    
    # Tab 3: Topic Modeling
    with tab3:
        st.subheader("Topic Modeling - Evolving Themes Over Time")
        st.markdown("Identify main topics and track how they evolve across different time periods.")
        
        # Prepare text data for validation
        texts = df['text'].tolist()
        n_samples = len(texts)
        
        # Determine maximum possible topics
        max_possible_topics = min(10, n_samples)
        
        col1, col2 = st.columns([1, 3])
        with col1:
            if max_possible_topics < 2:
                st.warning(f"⚠️ Need at least 2 texts for topic modeling. Currently have {n_samples}.")
                n_topics = 2
            else:
                n_topics = st.slider("Number of topics", 2, max_possible_topics, min(5, max_possible_topics))
            n_words = st.slider("Words per topic", 5, 15, 8)
        
        if st.button("Generate Topics"):
            if n_samples < 2:
                st.error("Cannot perform topic modeling with fewer than 2 texts. Please add more texts to your corpus.")
            else:
                with st.spinner("Analyzing topics..."):
                    # Vectorize
                    vectorizer = CountVectorizer(max_features=1000, stop_words='english', 
                                                min_df=1, max_df=0.8)
                    doc_term_matrix = vectorizer.fit_transform(texts)
                    
                    # Check if we have enough features
                    n_features = doc_term_matrix.shape[1]
                    
                    if n_features < n_topics:
                        st.warning(f"⚠️ The corpus has only {n_features} unique words, but {n_topics} topics were requested. Adjusting to {n_features} topics.")
                        n_topics_adjusted = min(n_topics, n_features, n_samples)
                    else:
                        n_topics_adjusted = min(n_topics, n_samples)
                    
                    if n_topics_adjusted < 2:
                        st.error("Cannot perform topic modeling. The corpus is too small or doesn't have enough unique words. Please add more varied texts.")
                    else:
                        # LDA
                        lda = LatentDirichletAllocation(n_components=n_topics_adjusted, random_state=42)
                        lda.fit(doc_term_matrix)
                        
                        # Get feature names
                        feature_names = vectorizer.get_feature_names_out()
                        
                        # Display topics
                        st.markdown("### Discovered Topics")
                        topic_words_list = []
                        for topic_idx, topic in enumerate(lda.components_):
                            top_words_idx = topic.argsort()[-n_words:][::-1]
                            top_words = [feature_names[i] for i in top_words_idx]
                            topic_words_list.append(top_words)
                            
                            st.markdown(f"**Topic {topic_idx + 1}:** {', '.join(top_words)}")
                        
                        # Topic distribution over time
                        topic_distributions = lda.transform(doc_term_matrix)
                        df_topics = df.copy()
                        for i in range(n_topics_adjusted):
                            df_topics[f'Topic_{i+1}'] = topic_distributions[:, i]
                        
                        # Visualize topic trends
                        topic_time = df_topics.groupby('year')[[f'Topic_{i+1}' for i in range(n_topics_adjusted)]].mean().reset_index()
                        
                        fig = go.Figure()
                        for i in range(n_topics_adjusted):
                            fig.add_trace(go.Scatter(
                                x=topic_time['year'],
                                y=topic_time[f'Topic_{i+1}'],
                                mode='lines+markers',
                                name=f'Topic {i+1}',
                                hovertemplate=f'<b>Topic {i+1}</b><br>Year: %{{x}}<br>Prevalence: %{{y:.3f}}<extra></extra>'
                            ))
                        
                        fig.update_layout(
                            title='Topic Prevalence Over Time',
                            xaxis_title='Year',
                            yaxis_title='Average Topic Strength',
                            height=500
                        )
                        st.plotly_chart(fig, use_container_width=True)
    
    # Tab 4: Sentiment Analysis
    with tab4:
        st.subheader("Sentiment Analysis Over Time")
        st.markdown("Track changes in emotional tone and sentiment polarity across different periods.")
        
        # Calculate sentiment
        sentiment_data = []
        for _, row in df.iterrows():
            blob = TextBlob(row['text'])
            sentiment_data.append({
                'year': row['year'],
                'title': row['title'],
                'genre': row['genre'],
                'polarity': blob.sentiment.polarity,
                'subjectivity': blob.sentiment.subjectivity,
                'sentiment_label': 'Positive' if blob.sentiment.polarity > 0.1 else ('Negative' if blob.sentiment.polarity < -0.1 else 'Neutral')
            })
        
        sent_df = pd.DataFrame(sentiment_data)
        
        # Sentiment over time
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = px.scatter(sent_df, x='year', y='polarity', color='sentiment_label',
                            hover_data=['title', 'genre'],
                            title='Sentiment Polarity Over Time',
                            labels={'polarity': 'Polarity Score', 'year': 'Year'},
                            color_discrete_map={'Positive': 'green', 'Neutral': 'gray', 'Negative': 'red'})
            fig1.add_hline(y=0, line_dash="dash", line_color="black", opacity=0.5)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            fig2 = px.scatter(sent_df, x='year', y='subjectivity', color='genre',
                            hover_data=['title'],
                            title='Subjectivity Over Time',
                            labels={'subjectivity': 'Subjectivity Score', 'year': 'Year'})
            st.plotly_chart(fig2, use_container_width=True)
        
        # Trend analysis
        avg_sentiment = sent_df.groupby('year').agg({
            'polarity': 'mean',
            'subjectivity': 'mean'
        }).reset_index()
        
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=avg_sentiment['year'], y=avg_sentiment['polarity'],
                                 mode='lines+markers', name='Polarity',
                                 line=dict(color='blue', width=2)))
        fig3.add_trace(go.Scatter(x=avg_sentiment['year'], y=avg_sentiment['subjectivity'],
                                 mode='lines+markers', name='Subjectivity',
                                 line=dict(color='orange', width=2)))
        fig3.update_layout(title='Average Sentiment Trends',
                          xaxis_title='Year',
                          yaxis_title='Score',
                          height=400)
        st.plotly_chart(fig3, use_container_width=True)
        
        # Sentiment distribution
        st.markdown("### Sentiment Distribution")
        sentiment_counts = sent_df['sentiment_label'].value_counts()
        fig4 = px.pie(values=sentiment_counts.values, names=sentiment_counts.index,
                     title='Overall Sentiment Distribution',
                     color=sentiment_counts.index,
                     color_discrete_map={'Positive': 'green', 'Neutral': 'gray', 'Negative': 'red'})
        st.plotly_chart(fig4, use_container_width=True)
    
    # Tab 5: Word Clouds
    with tab5:
        st.subheader("Word Cloud Visualization")
        st.markdown("Visual representation of most frequent words by time period.")
        
        # Time period selector
        years_available = sorted(df['year'].unique())
        selected_year = st.selectbox("Select time period", ['All Years'] + years_available)
        
        # Filter data
        if selected_year == 'All Years':
            text_to_analyze = ' '.join(df['text'].tolist())
            title_suffix = "All Time Periods"
        else:
            text_to_analyze = ' '.join(df[df['year'] == selected_year]['text'].tolist())
            title_suffix = f"Year {selected_year}"
        
        # Generate word cloud
        if text_to_analyze:
            wordcloud = WordCloud(width=800, height=400, 
                                background_color='white',
                                stopwords=stopwords.words('english'),
                                colormap='viridis',
                                max_words=100).generate(text_to_analyze)
            
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            ax.set_title(f'Word Cloud - {title_suffix}', fontsize=16, pad=20)
            st.pyplot(fig)
            
            # Word frequency table
            with st.expander("View Word Frequencies"):
                tokens = word_tokenize(text_to_analyze.lower())
                tokens = [t for t in tokens if t.isalnum() and t not in stopwords.words('english')]
                word_freq = Counter(tokens).most_common(30)
                freq_df = pd.DataFrame(word_freq, columns=['Word', 'Frequency'])
                
                col1, col2 = st.columns([2, 1])
                with col1:
                    fig_bar = px.bar(freq_df, x='Word', y='Frequency',
                                    title='Top 30 Most Frequent Words')
                    st.plotly_chart(fig_bar, use_container_width=True)
                with col2:
                    st.dataframe(freq_df, use_container_width=True, height=400)
    
    # Tab 6: Export Data
    with tab6:
        st.subheader("Export Analysis Results")
        st.markdown("Download your analysis results in various formats.")
        
        export_col1, export_col2 = st.columns(2)
        
        with export_col1:
            st.markdown("#### Corpus Data")
            csv_corpus = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Corpus (CSV)",
                data=csv_corpus,
                file_name="corpus_data.csv",
                mime="text/csv"
            )
            
            json_corpus = df.to_json(orient='records', indent=2)
            st.download_button(
                label="📥 Download Corpus (JSON)",
                data=json_corpus,
                file_name="corpus_data.json",
                mime="application/json"
            )
        
        with export_col2:
            st.markdown("#### Sentiment Analysis")
            if 'sent_df' in locals():
                csv_sentiment = sent_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Sentiment Data (CSV)",
                    data=csv_sentiment,
                    file_name="sentiment_analysis.csv",
                    mime="text/csv"
                )
        
        # Summary report
        st.markdown("#### Generate Summary Report")
        if st.button("Generate Text Summary"):
            report = f"""
CULTURAL SHIFTS IN LANGUAGE USE - ANALYSIS REPORT
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

CORPUS OVERVIEW
===============
Total Texts: {len(df)}
Year Range: {df['year'].min()} - {df['year'].max()}
Genres: {', '.join(df['genre'].unique())}
Total Words: {total_words:,}

TEXTS BY YEAR
=============
{df.groupby('year').size().to_string()}

GENRE DISTRIBUTION
==================
{df['genre'].value_counts().to_string()}

SENTIMENT SUMMARY
=================
Average Polarity: {sent_df['polarity'].mean():.3f}
Average Subjectivity: {sent_df['subjectivity'].mean():.3f}

Sentiment Distribution:
{sent_df['sentiment_label'].value_counts().to_string()}

Analysis complete. Use the tabs above for detailed visualizations.
"""
            st.download_button(
                label="📥 Download Summary Report (TXT)",
                data=report,
                file_name="analysis_summary.txt",
                mime="text/plain"
            )
            
            with st.expander("Preview Report"):
                st.text(report)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Cultural Shifts Analyzer | Built with Streamlit</p>
    <p>Upload your historical texts to discover how language and culture evolve over time</p>
</div>
""", unsafe_allow_html=True)
