from flask import render_template, request, redirect, url_for, flash, jsonify
from flask_login import login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from app import db
from app.models import User, AnalysisHistory
from app.forms import RegistrationForm, LoginForm, SentimentForm
from app.sentiment_analyzer import SentimentAnalyzer
from flask import current_app as app

# Initialize analyzer
analyzer = SentimentAnalyzer()


@app.route('/')
def index():
    """Home page with sentiment analysis form"""
    form = SentimentForm()
    return render_template('index.html', form=form)


@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze sentiment of submitted text"""
    form = SentimentForm()

    if form.validate_on_submit():
        text = form.text.data.strip()

        if not text:
            flash('Please enter some text to analyze.', 'danger')
            return redirect(url_for('index'))

        # Perform sentiment analysis
        result = analyzer.analyze(text)

        # Save to database
        try:
            history = AnalysisHistory(
                user_id=current_user.id if current_user.is_authenticated else None,
                input_text=text,
                sentiment=result['sentiment'],
                confidence=result['confidence'],
                positive_score=result.get('positive_score', 0),
                negative_score=result.get('negative_score', 0),
                neutral_score=result.get('neutral_score', 0)
            )
            db.session.add(history)
            db.session.commit()
        except Exception as e:
            print(f"Database error: {e}")
            db.session.rollback()

        return render_template('result.html', result=result, form=form)

    flash('Invalid input. Please try again.', 'danger')
    return redirect(url_for('index'))


@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """API endpoint for sentiment analysis"""
    data = request.get_json()

    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400

    text = data['text'].strip()

    if not text:
        return jsonify({'error': 'Empty text provided'}), 400

    result = analyzer.analyze(text)
    return jsonify(result)


@app.route('/history')
@login_required
def history():
    """Show analysis history for logged-in user"""
    analyses = AnalysisHistory.query.filter_by(
        user_id=current_user.id
    ).order_by(AnalysisHistory.created_at.desc()).limit(50).all()

    return render_template('history.html', analyses=analyses)


@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    """User registration"""
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    form = RegistrationForm()

    if form.validate_on_submit():
        hashed_password = generate_password_hash(form.password.data)
        user = User(
            username=form.username.data,
            email=form.email.data,
            password=hashed_password
        )

        try:
            db.session.add(user)
            db.session.commit()
            flash('Account created successfully! Please login.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            flash('Registration failed. Please try again.', 'danger')

    return render_template('register.html', form=form)


@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login"""
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    form = LoginForm()

    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data).first()

        if user and check_password_hash(user.password, form.password.data):
            login_user(user)
            flash(f'Welcome back, {user.username}!', 'success')
            next_page = request.args.get('next')
            return redirect(next_page if next_page else url_for('index'))
        else:
            flash('Invalid email or password.', 'danger')

    return render_template('login.html', form=form)


@app.route('/logout')
@login_required
def logout():
    """User logout"""
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))


@app.route('/delete_history/<int:analysis_id>', methods=['POST'])
@login_required
def delete_history(analysis_id):
    """Delete a specific analysis from history"""
    analysis = AnalysisHistory.query.get_or_404(analysis_id)

    if analysis.user_id != current_user.id:
        flash('Unauthorized action.', 'danger')
        return redirect(url_for('history'))

    try:
        db.session.delete(analysis)
        db.session.commit()
        flash('Analysis deleted successfully.', 'success')
    except Exception:
        db.session.rollback()
        flash('Error deleting analysis.', 'danger')

    return redirect(url_for('history'))