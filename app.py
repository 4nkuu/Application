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
    resources = ['punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except:
            pass

download_nltk_data()

# Page configuration
st.set_page_config(
    page_title="LinguaFlow - Cultural Shift Analyzer",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #6366f1;
        --secondary-color: #8b5cf6;
        --accent-color: #ec4899;
        --bg-dark: #1e1b4b;
        --text-light: #f8fafc;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    }
    
    .main-title {
        color: white;
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .subtitle {
        color: #e0e7ff;
        font-size: 1.2rem;
        margin-top: 0.5rem;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        color: white;
        text-align: center;
        margin-bottom: 1rem;
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
    }
    
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Analysis cards */
    .analysis-card {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        margin-bottom: 1.5rem;
        border-left: 4px solid #667eea;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #f1f5f9;
        border-radius: 8px 8px 0 0;
        padding: 12px 24px;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    /* Data info box */
    .data-info {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #f59e0b;
        margin: 1rem 0;
    }
    
    /* Success message */
    .success-box {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #10b981;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="main-header">
    <h1 class="main-title">🔮 LinguaFlow</h1>
    <p class="subtitle">Discover Cultural & Linguistic Evolution Through Time</p>
</div>
""", unsafe_allow_html=True)

# Initialize session state
if 'corpus_data' not in st.session_state:
    st.session_state.corpus_data = []
if 'processed' not in st.session_state:
    st.session_state.processed = False

# Sidebar with modern design
with st.sidebar:
    st.markdown("### 📊 Data Management")
    
    upload_method = st.radio(
        "Choose upload method:",
        ["📝 Manual Entry", "🎯 Sample Data"],
        label_visibility="collapsed"
    )
    
    if "Sample" in upload_method:
        st.markdown("---")
        st.markdown("**Quick Start**")
        st.caption("Load pre-configured historical texts spanning 170 years")
        
        if st.button("🚀 Load Sample Corpus", use_container_width=True):
            sample_texts = [
                {
                    "year": 1850,
                    "text": "The gentleman walked through the cobblestone streets, greeting his acquaintances with courtesy and respect. Society demanded proper comportment and adherence to tradition. Ladies wore elegant gowns and gentlemen donned top hats in this era of industrial revolution.",
                    "genre": "Fiction",
                    "title": "Victorian Era Novel"
                },
                {
                    "year": 1920,
                    "text": "The modern woman embraced new freedoms, driving automobiles and participating in political discourse. The Great War had changed society forever. Jazz music filled the speakeasies as the roaring twenties brought unprecedented social transformation.",
                    "genre": "Fiction",
                    "title": "Post-War Literature"
                },
                {
                    "year": 1960,
                    "text": "Revolutionary ideas spread through universities and streets. Youth challenged establishment values, seeking peace, equality, and civil rights for all people. The counterculture movement questioned traditional authority and promoted individual freedom and expression.",
                    "genre": "Non-Fiction",
                    "title": "Cultural Revolution Essay"
                },
                {
                    "year": 2000,
                    "text": "The internet connected people globally, creating digital communities and new forms of communication. Technology transformed how we work, learn, and interact. Email, websites, and early social networks were reshaping human relationships and business models.",
                    "genre": "Non-Fiction",
                    "title": "Digital Age Analysis"
                },
                {
                    "year": 2020,
                    "text": "Social media platforms shaped public discourse while artificial intelligence and machine learning revolutionized industries. Remote work became normalized during global challenges. Streaming services, smartphones, and cloud computing defined modern life.",
                    "genre": "Technology",
                    "title": "Contemporary Tech Report"
                }
            ]
            st.session_state.corpus_data = sample_texts
            st.session_state.processed = False
            st.success(f"✅ Loaded {len(sample_texts)} texts!")
    
    else:
        st.markdown("---")
        st.markdown("**Add New Text**")
        
        with st.form("text_upload_form"):
            title = st.text_input("📖 Title/Source")
            year = st.number_input("📅 Publication Year", min_value=1500, max_value=2025, value=2000)
            genre = st.text_input("🎭 Genre", placeholder="Fiction, Poetry, etc.")
            text = st.text_area("✍️ Text Content", height=200, placeholder="Paste your text here...")
            
            submitted = st.form_submit_button("➕ Add to Corpus", use_container_width=True)
            
            if submitted:
                if title and text and year:
                    st.session_state.corpus_data.append({
                        "title": title,
                        "year": year,
                        "genre": genre if genre else "Unknown",
                        "text": text
                    })
                    st.session_state.processed = False
                    st.success(f"✅ Added: {title}")
                else:
                    st.error("⚠️ Please fill in all required fields")
    
    # Display corpus info
    if st.session_state.corpus_data:
        st.markdown("---")
        st.markdown("### 📚 Current Corpus")
        st.info(f"**{len(st.session_state.corpus_data)}** texts loaded")
        
        if st.button("🗑️ Clear All Data", use_container_width=True):
            st.session_state.corpus_data = []
            st.session_state.processed = False
            st.rerun()
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.caption("LinguaFlow analyzes linguistic and cultural evolution through advanced NLP techniques including n-gram analysis, topic modeling, and sentiment tracking.")

# Main content
if not st.session_state.corpus_data:
    st.markdown("""
    <div class="data-info">
        <h3>👈 Get Started</h3>
        <p>Begin your analysis by either:</p>
        <ul>
            <li>Loading sample data to explore the features</li>
            <li>Adding your own texts with temporal metadata</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature showcase
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🔤 N-gram Analysis")
        st.write("Track word and phrase frequencies across time periods")
    with col2:
        st.markdown("### 📈 Topic Modeling")
        st.write("Discover evolving themes using machine learning")
    with col3:
        st.markdown("### 😊 Sentiment Trends")
        st.write("Analyze emotional shifts in your corpus")
    
else:
    # Create DataFrame
    df = pd.DataFrame(st.session_state.corpus_data)
    df = df.sort_values('year')
    
    # Metrics Dashboard
    st.markdown("## 📊 Corpus Analytics Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_texts = len(df)
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{total_texts}</p>
            <p class="metric-label">Total Texts</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        year_range = f"{df['year'].min()}-{df['year'].max()}"
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{year_range}</p>
            <p class="metric-label">Time Span</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        genres = df['genre'].nunique()
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{genres}</p>
            <p class="metric-label">Genres</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        total_words = df['text'].apply(lambda x: len(word_tokenize(str(x)))).sum()
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{total_words:,}</p>
            <p class="metric-label">Total Words</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Corpus details in expander
    with st.expander("📋 View Detailed Corpus Information"):
        display_df = df.copy()
        display_df['text_preview'] = display_df['text'].apply(lambda x: str(x)[:150] + "..." if len(str(x)) > 150 else str(x))
        st.dataframe(
            display_df[['year', 'title', 'genre', 'text_preview']],
            use_container_width=True,
            height=300
        )
    
    # Analysis Tabs
    st.markdown("## 🔬 Analysis Tools")
    
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🔤 N-grams",
        "🔗 Co-occurrence",
        "📈 Topics",
        "😊 Sentiment",
        "☁️ Word Clouds",
        "📤 Export"
    ])
    
    # Tab 1: N-gram Analysis
    with tab1:
        st.markdown("### N-gram Frequency Evolution")
        st.caption("Discover how specific words and phrases change in popularity over time")
        
        col_left, col_right = st.columns([1, 3])
        
        with col_left:
            st.markdown("**Configuration**")
            ngram_size = st.selectbox("N-gram size", [1, 2, 3], format_func=lambda x: f"{x}-gram")
            top_n = st.slider("Top n-grams to display", 5, 30, 10)
            remove_stops = st.checkbox("Remove stopwords", value=True)
        
        with col_right:
            # Process n-grams
            stop_words = set(stopwords.words('english')) if remove_stops else set()
            
            ngram_data = []
            for _, row in df.iterrows():
                tokens = word_tokenize(str(row['text']).lower())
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
                top_ngrams = ngram_df.groupby('ngram')['count'].sum().nlargest(top_n).index.tolist()
                filtered_ngram_df = ngram_df[ngram_df['ngram'].isin(top_ngrams)]
                trend_df = filtered_ngram_df.groupby(['year', 'ngram'])['count'].sum().reset_index()
                
                fig = px.line(trend_df, x='year', y='count', color='ngram',
                             title=f'Top {top_n} {ngram_size}-grams Over Time',
                             labels={'count': 'Frequency', 'year': 'Year', 'ngram': 'N-gram'},
                             markers=True,
                             template='plotly_white')
                fig.update_layout(height=500, hovermode='x unified')
                st.plotly_chart(fig, use_container_width=True)
                
                with st.expander("📊 Detailed Data Table"):
                    pivot_table = trend_df.pivot(index='ngram', columns='year', values='count').fillna(0)
                    st.dataframe(pivot_table, use_container_width=True)
            else:
                st.warning("⚠️ No n-grams found. Try adjusting your filters.")
    
    # Tab 2: Word Co-occurrence
    with tab2:
        st.markdown("### Word Co-occurrence Patterns")
        st.caption("Explore which words appear together and how associations evolve")
        
        col_left, col_right = st.columns([1, 3])
        
        with col_left:
            st.markdown("**Configuration**")
            target_word = st.text_input("Target word", "society").lower()
            window_size = st.slider("Context window", 2, 10, 5)
            top_cooc = st.slider("Top co-occurring words", 5, 20, 10)
        
        with col_right:
            cooccurrence_data = defaultdict(lambda: defaultdict(int))
            
            for _, row in df.iterrows():
                tokens = word_tokenize(str(row['text']).lower())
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
                cooc_matrix = []
                for year in sorted(cooccurrence_data.keys()):
                    for word, count in Counter(cooccurrence_data[year]).most_common(top_cooc):
                        cooc_matrix.append({'year': year, 'word': word, 'count': count})
                
                cooc_df = pd.DataFrame(cooc_matrix)
                
                if not cooc_df.empty:
                    fig = px.bar(cooc_df, x='word', y='count', color='year',
                                title=f'Words Co-occurring with "{target_word}"',
                                labels={'count': 'Co-occurrence Count', 'word': 'Word'},
                                barmode='group',
                                template='plotly_white')
                    fig.update_layout(height=500)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    pivot_cooc = cooc_df.pivot_table(index='word', columns='year', values='count', fill_value=0)
                    if not pivot_cooc.empty:
                        fig_heat = px.imshow(pivot_cooc,
                                            title=f'Co-occurrence Heatmap: "{target_word}"',
                                            labels=dict(x="Year", y="Word", color="Count"),
                                            color_continuous_scale='Viridis',
                                            aspect="auto",
                                            template='plotly_white')
                        st.plotly_chart(fig_heat, use_container_width=True)
                else:
                    st.warning(f'⚠️ No co-occurrences found for "{target_word}"')
            else:
                st.info(f'ℹ️ Word "{target_word}" not found in corpus.')
    
    # Tab 3: Topic Modeling
    with tab3:
        st.markdown("### Topic Evolution Analysis")
        st.caption("Uncover hidden themes and track their prevalence over time")
        
        texts = df['text'].tolist()
        n_samples = len(texts)
        max_possible_topics = min(10, n_samples)
        
        col_left, col_right = st.columns([1, 3])
        
        with col_left:
            st.markdown("**Configuration**")
            if max_possible_topics < 2:
                st.warning(f"⚠️ Need at least 2 texts. Currently: {n_samples}")
                n_topics = 2
            else:
                n_topics = st.slider("Number of topics", 2, max_possible_topics, min(5, max_possible_topics))
            n_words = st.slider("Words per topic", 5, 15, 8)
            
            run_analysis = st.button("🚀 Generate Topics", use_container_width=True)
        
        with col_right:
            if run_analysis:
                if n_samples < 2:
                    st.error("⚠️ Cannot perform topic modeling with fewer than 2 texts.")
                else:
                    with st.spinner("🔄 Analyzing topics..."):
                        vectorizer = CountVectorizer(max_features=1000, stop_words='english', min_df=1, max_df=0.8)
                        doc_term_matrix = vectorizer.fit_transform([str(t) for t in texts])
                        
                        n_features = doc_term_matrix.shape[1]
                        
                        if n_features < n_topics:
                            st.warning(f"⚠️ Only {n_features} unique words found. Adjusting to {n_features} topics.")
                            n_topics_adjusted = min(n_topics, n_features, n_samples)
                        else:
                            n_topics_adjusted = min(n_topics, n_samples)
                        
                        if n_topics_adjusted < 2:
                            st.error("⚠️ Corpus too small. Add more varied texts.")
                        else:
                            lda = LatentDirichletAllocation(n_components=n_topics_adjusted, random_state=42)
                            lda.fit(doc_term_matrix)
                            
                            feature_names = vectorizer.get_feature_names_out()
                            
                            st.markdown("#### 🎯 Discovered Topics")
                            
                            for topic_idx, topic in enumerate(lda.components_):
                                top_words_idx = topic.argsort()[-n_words:][::-1]
                                top_words = [str(feature_names[i]) for i in top_words_idx]
                                
                                st.markdown(f"**Topic {topic_idx + 1}:** {', '.join(top_words)}")
                            
                            topic_distributions = lda.transform(doc_term_matrix)
                            df_topics = df.copy()
                            for i in range(n_topics_adjusted):
                                df_topics[f'Topic_{i+1}'] = topic_distributions[:, i]
                            
                            topic_time = df_topics.groupby('year')[[f'Topic_{i+1}' for i in range(n_topics_adjusted)]].mean().reset_index()
                            
                            fig = go.Figure()
                            for i in range(n_topics_adjusted):
                                fig.add_trace(go.Scatter(
                                    x=topic_time['year'],
                                    y=topic_time[f'Topic_{i+1}'],
                                    mode='lines+markers',
                                    name=f'Topic {i+1}',
                                    hovertemplate=f'<b>Topic {i+1}</b><br>Year: %{{x}}<br>Strength: %{{y:.3f}}<extra></extra>'
                                ))
                            
                            fig.update_layout(
                                title='Topic Strength Over Time',
                                xaxis_title='Year',
                                yaxis_title='Average Topic Strength',
                                height=500,
                                template='plotly_white',
                                hovermode='x unified'
                            )
                            st.plotly_chart(fig, use_container_width=True)
    
    # Tab 4: Sentiment Analysis
    with tab4:
        st.markdown("### Sentiment Dynamics")
        st.caption("Trace emotional patterns and shifts across your corpus")
        
        sentiment_data = []
        for _, row in df.iterrows():
            blob = TextBlob(str(row['text']))
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            sentiment_data.append({
                'year': row['year'],
                'title': row['title'],
                'genre': row['genre'],
                'polarity': polarity,
                'subjectivity': subjectivity,
                'sentiment_label': 'Positive' if polarity > 0.1 else ('Negative' if polarity < -0.1 else 'Neutral')
            })
        
        sent_df = pd.DataFrame(sentiment_data)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = px.scatter(sent_df, x='year', y='polarity', color='sentiment_label',
                            hover_data=['title', 'genre'],
                            title='Sentiment Polarity Timeline',
                            labels={'polarity': 'Polarity', 'year': 'Year'},
                            color_discrete_map={'Positive': '#10b981', 'Neutral': '#6b7280', 'Negative': '#ef4444'},
                            template='plotly_white')
            fig1.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
            fig1.update_layout(height=400)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            fig2 = px.scatter(sent_df, x='year', y='subjectivity', color='genre',
                            hover_data=['title'],
                            title='Subjectivity Timeline',
                            labels={'subjectivity': 'Subjectivity', 'year': 'Year'},
                            template='plotly_white')
            fig2.update_layout(height=400)
            st.plotly_chart(fig2, use_container_width=True)
        
        avg_sentiment = sent_df.groupby('year').agg({'polarity': 'mean', 'subjectivity': 'mean'}).reset_index()
        
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=avg_sentiment['year'], y=avg_sentiment['polarity'],
                                 mode='lines+markers', name='Polarity',
                                 line=dict(color='#667eea', width=3)))
        fig3.add_trace(go.Scatter(x=avg_sentiment['year'], y=avg_sentiment['subjectivity'],
                                 mode='lines+markers', name='Subjectivity',
                                 line=dict(color='#f59e0b', width=3)))
        fig3.update_layout(title='Average Sentiment Trends',
                          xaxis_title='Year',
                          yaxis_title='Score',
                          height=400,
                          template='plotly_white',
                          hovermode='x unified')
        st.plotly_chart(fig3, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            sentiment_counts = sent_df['sentiment_label'].value_counts()
            fig4 = px.pie(values=sentiment_counts.values, names=sentiment_counts.index,
                         title='Sentiment Distribution',
                         color=sentiment_counts.index,
                         color_discrete_map={'Positive': '#10b981', 'Neutral': '#6b7280', 'Negative': '#ef4444'},
                         template='plotly_white')
            st.plotly_chart(fig4, use_container_width=True)
        
        with col2:
            st.markdown("#### 📊 Sentiment Statistics")
            st.metric("Average Polarity", f"{sent_df['polarity'].mean():.3f}")
            st.metric("Average Subjectivity", f"{sent_df['subjectivity'].mean():.3f}")
            st.metric("Most Positive", sent_df.loc[sent_df['polarity'].idxmax()]['title'])
    
    # Tab 5: Word Clouds
    with tab5:
        st.markdown("### Visual Word Frequency")
        st.caption("See the most prominent words at a glance")
        
        years_available = sorted(df['year'].unique())
        selected_year = st.selectbox("Select time period", ['All Years'] + list(years_available))
        
        if selected_year == 'All Years':
            text_to_analyze = ' '.join(df['text'].astype(str).tolist())
            title_suffix = "All Time Periods"
        else:
            text_to_analyze = ' '.join(df[df['year'] == selected_year]['text'].astype(str).tolist())
            title_suffix = f"Year {selected_year}"
        
        if text_to_analyze:
            wordcloud = WordCloud(width=1200, height=600,
                                background_color='white',
                                stopwords=stopwords.words('english'),
                                colormap='viridis',
                                max_words=100).generate(text_to_analyze)
            
            fig, ax = plt.subplots(figsize=(14, 7))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            ax.set_title(f'Word Cloud - {title_suffix}', fontsize=18, pad=20, fontweight='bold')
            st.pyplot(fig)
            
            with st.expander("📊 View Word Frequency Table"):
                tokens = word_tokenize(text_to_analyze.lower())
                tokens = [t for t in tokens if t.isalnum() and t not in stopwords.words('english')]
                word_freq = Counter(tokens).most_common(30)
                freq_df = pd.DataFrame(word_freq, columns=['Word', 'Frequency'])
                
                col1, col2 = st.columns([2, 1])
                with col1:
                    fig_bar = px.bar(freq_df, x='Word', y='Frequency',
                                    title='Top 30 Most Frequent Words',
                                    template='plotly_white')
                    fig_bar.update_traces(marker_color='#667eea')
                    st.plotly_chart(fig_bar, use_container_width=True)
                with col2:
                    st.dataframe(freq_df, use_container_width=True, height=400)
    
    # Tab 6: Export
    with tab6:
        st.markdown("### Export Your Analysis")
        st.caption("Download your data and insights")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### 📚 Corpus Data")
            csv_corpus = df.to_csv(index=False)
            st.download_button(
                label="⬇️ Download CSV",
                data=csv_corpus,
                file_name="corpus_data.csv",
                mime="text/csv",
                use_container_width=True
            )
            
            json_corpus = df.to_json(orient='records', indent=2)
            st.download_button(
                label="⬇️ Download JSON",
                data=json_corpus,
                file_name="corpus_data.json",
                mime="application/json",
                use_container_width=True
            )
        
        with col2:
            st.markdown("#### 😊 Sentiment Data")
            if 'sent_df' in locals():
                csv_sentiment = sent_df.to_csv(index=False)
                st.download_button(
                    label="⬇️ Download CSV",
                    data=csv_sentiment,
                    file_name="sentiment_analysis.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        
        with col3:
            st.markdown("#### 📝 Summary Report")
            report = f"""
LINGUAFLOW - CULTURAL SHIFT ANALYSIS REPORT
=========================================
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

CORPUS OVERVIEW
--------------
Total Texts: {len(df)}
Year Range: {df['year'].min()} - {df['year'].max()}
Genres: {', '.join(df['genre'].unique())}
Total Words: {total_words:,}

TEXTS BY YEAR
-------------
{df.groupby('year').size().to_string()}

GENRE DISTRIBUTION
-----------------
{df['genre'].value_counts().to_string()}

SENTIMENT SUMMARY
----------------
Average Polarity: {sent_df['polarity'].mean():.3f}
Average Subjectivity: {sent_df['subjectivity'].mean():.3f}

Sentiment Distribution:
{sent_df['sentiment_label'].value_counts().to_string()}

---
Analysis powered by LinguaFlow
"""
            st.download_button(
                label="⬇️ Download Report",
                data=report,
                file_name="analysis_summary.txt",
                mime="text/plain",
                use_container_width=True
            )

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; color: #64748b; padding: 2rem; border-top: 1px solid #e2e8f0;'>
    <p style='font-size: 1.1rem; font-weight: 600;'>🔮 LinguaFlow - Cultural Shift Analyzer</p>
    <p style='font-size: 0.9rem;'>Powered by Advanced NLP & Machine Learning</p>
</div>
""", unsafe_allow_html=True)
