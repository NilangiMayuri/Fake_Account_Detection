import os
from flask import Flask, render_template, redirect, url_for, flash, session
from flask_bcrypt import Bcrypt
from flask_sqlalchemy import SQLAlchemy
from config import SECRET_KEY, SQLALCHEMY_DATABASE_URI, MODEL_PATH
from app.forms import LoginForm, SignupForm, PredictionForm
from app.models import db, User
from src.predict import explain_prediction, load_pipeline, predict_account

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['SECRET_KEY'] = SECRET_KEY
app.config['SQLALCHEMY_DATABASE_URI'] = SQLALCHEMY_DATABASE_URI
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['WTF_CSRF_ENABLED'] = True

bcrypt = Bcrypt(app)
db.init_app(app)

model_pipeline = None


def load_model():
    global model_pipeline
    try:
        model_pipeline = load_pipeline(MODEL_PATH)
    except FileNotFoundError:
        model_pipeline = None
        app.logger.warning('Prediction model not found at %s', MODEL_PATH)


with app.app_context():
    db.create_all()
    load_model()


def current_user():
    return session.get('username')


@app.route('/')
def home():
    if current_user():
        form = PredictionForm()
        return render_template('index.html', form=form)
    return render_template('home.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user():
        return redirect(url_for('home'))

    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(username=form.username.data).first()
        if user and bcrypt.check_password_hash(user.password_hash, form.password.data):
            session['username'] = user.username
            flash('Logged in successfully.', 'success')
            return redirect(url_for('home'))
        flash('Invalid username or password.', 'danger')

    return render_template('login.html', form=form)


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user():
        return redirect(url_for('home'))

    form = SignupForm()
    if form.validate_on_submit():
        existing_user = User.query.filter_by(username=form.username.data).first()
        if existing_user:
            flash('Username already exists.', 'warning')
        else:
            password_hash = bcrypt.generate_password_hash(form.password.data).decode('utf-8')
            user = User(username=form.username.data, password_hash=password_hash)
            db.session.add(user)
            db.session.commit()
            session['username'] = user.username
            flash('Account created successfully.', 'success')
            return redirect(url_for('home'))

    return render_template('signup.html', form=form)


@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if not current_user():
        return redirect(url_for('login'))

    form = PredictionForm()
    prediction_text = None
    confidence_text = None
    explanation_text = None

    if form.validate_on_submit():
        if model_pipeline is None:
            flash('Prediction model is not available. Train the model first.', 'warning')
        else:
            input_data = {
                'platform': form.platform.data,
                'has_profile_pic': int(form.has_profile_pic.data),
                'bio_length': form.bio_length.data,
                'followers': form.followers.data,
                'following': form.following.data,
                'account_age_days': form.account_age_days.data,
                'posts': form.posts.data,
                'posts_per_day': float(form.posts_per_day.data),
                'verified': int(form.verified.data),
            }
            prediction, probability = predict_account(model_pipeline, input_data)
            prediction_text = 'Fake Account' if prediction == 1 else 'Real Account'
            if probability is not None:
                confidence_text = f'Confidence: {probability * 100:.1f}%'
            explanation_text = explain_prediction(input_data, probability=probability, prediction=prediction)

    return render_template(
        'index.html',
        form=form,
        prediction_text=prediction_text,
        confidence_text=confidence_text,
        explanation_text=explanation_text,
    )


@app.route('/results')
def results():
    if not current_user():
        return redirect(url_for('login'))
    return render_template('results.html')


if __name__ == '__main__':
    app.run(debug=True)
