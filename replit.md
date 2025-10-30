# LinguaFlow - Cultural Shift Analyzer

## Overview

LinguaFlow is a modern, visually-enhanced Streamlit web application designed to analyze linguistic and cultural evolution in text corpora over time. The application features a contemporary UI with gradient styling, interactive visualizations, and an intuitive user experience. Users can upload text documents with temporal metadata to explore patterns in language use, including n-gram frequency trends, topic modeling, sentiment analysis, and cultural shifts. This tool is particularly suited for analyzing book collections, historical documents, or any time-series text data to understand how language and themes evolve across different periods.

## Recent Updates (October 30, 2025)

- **Modern UI Redesign**: Implemented custom CSS with gradient styling, improved visual hierarchy, and modern card-based layouts
- **Brand Update**: Renamed to "LinguaFlow" with new branding and design language
- **Enhanced UX**: Added metric cards dashboard, improved tab navigation, and better visual feedback
- **NLTK Fix**: Resolved tokenization issues by updating NLTK resource downloads to include punkt_tab and related models
- **Sample Data Enhancement**: Expanded sample texts with richer content for better demonstration

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit - chosen for its simplicity in creating data-focused web applications without requiring extensive frontend development
- **Interactive Visualization**: Plotly (Express and Graph Objects) - provides interactive, publication-quality charts that allow users to explore data dynamically
- **Static Visualization**: Matplotlib and Seaborn - used for specialized visualizations like word clouds and statistical plots
- **Layout**: Wide layout configuration to maximize screen real estate for data visualizations and analysis results

### Data Processing Pipeline
- **Text Processing**: NLTK (Natural Language Toolkit) - comprehensive library for tokenization, stopword removal, part-of-speech tagging, and linguistic analysis
- **Sentiment Analysis**: TextBlob - provides simple sentiment polarity and subjectivity scoring for text segments
- **Feature Extraction**: Scikit-learn (CountVectorizer, TfidfVectorizer) - converts text into numerical representations for machine learning tasks
- **Topic Modeling**: Latent Dirichlet Allocation (LDA) - unsupervised learning method to discover abstract topics within the text corpus
- **N-gram Analysis**: NLTK ngrams utility - identifies common phrase patterns (bigrams, trigrams) to track linguistic trends

### Caching Strategy
- **Resource Caching**: `@st.cache_resource` decorator for NLTK data downloads - ensures linguistic resources are downloaded only once and shared across user sessions, improving performance and reducing initialization time

### Data Handling
- **Input Format**: Pandas DataFrames - expected to contain text content and temporal metadata (dates, years, or time periods)
- **Text Preprocessing**: Regular expressions (re module) for text cleaning and normalization
- **Word Cloud Generation**: WordCloud library for visual representation of term frequencies

### Design Patterns
- **Lazy Loading**: NLTK resources are checked before download to avoid unnecessary operations
- **Error Handling**: Try-except blocks around NLTK resource loading to gracefully handle missing data
- **Modularity**: Separate concerns between data download, configuration, and main application logic (though main.py appears to be a placeholder)

## External Dependencies

### Python Libraries
- **streamlit** - Web application framework
- **pandas** - Data manipulation and analysis
- **plotly** - Interactive visualization library
- **nltk** - Natural language processing toolkit
- **textblob** - Simplified text processing and sentiment analysis
- **scikit-learn** - Machine learning library for feature extraction and topic modeling
- **wordcloud** - Word cloud generation
- **matplotlib** - Static plotting library
- **seaborn** - Statistical data visualization
- **json** - JSON data handling (standard library)
- **re** - Regular expressions (standard library)
- **io** - Stream handling (standard library)
- **collections** - Specialized container datatypes (standard library)

### NLTK Data Resources
- **punkt** - Sentence tokenization models
- **stopwords** - Common words to filter from analysis
- **averaged_perceptron_tagger** - Part-of-speech tagging models

### Expected Data Format
The application expects uploaded data to include:
- Text content (book texts, documents, or other textual data)
- Temporal metadata (publication dates, time periods, or chronological information)
- The specific input mechanism and format are not yet implemented in the current codebase

### Infrastructure
- **Deployment Target**: Replit or similar cloud-based Python environment
- **No Database**: Current architecture does not include persistent data storage; all analysis is performed in-memory on uploaded data