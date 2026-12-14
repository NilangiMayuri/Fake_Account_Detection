from flask_wtf import FlaskForm
from wtforms import BooleanField, IntegerField, SelectField, StringField, DecimalField, PasswordField, SubmitField
from wtforms.validators import DataRequired, NumberRange, Length

PLATFORM_CHOICES = [
    ('Twitter', 'Twitter'),
    ('Instagram', 'Instagram'),
    ('Facebook', 'Facebook')
]

class LoginForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired(), Length(min=3, max=64)])
    password = PasswordField('Password', validators=[DataRequired(), Length(min=6, max=128)])
    submit = SubmitField('Sign In')

class SignupForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired(), Length(min=3, max=64)])
    password = PasswordField('Password', validators=[DataRequired(), Length(min=6, max=128)])
    submit = SubmitField('Create Account')

class PredictionForm(FlaskForm):
    platform = SelectField('Platform', choices=PLATFORM_CHOICES, validators=[DataRequired()])
    has_profile_pic = SelectField('Has Profile Picture', choices=[('0','No'), ('1','Yes')], validators=[DataRequired()])
    bio_length = IntegerField('Bio Length', validators=[DataRequired(), NumberRange(min=0, max=500)])
    followers = IntegerField('Followers', validators=[DataRequired(), NumberRange(min=0, max=10000000)])
    following = IntegerField('Following', validators=[DataRequired(), NumberRange(min=0, max=10000000)])
    account_age_days = IntegerField('Account Age (days)', validators=[DataRequired(), NumberRange(min=0, max=50000)])
    posts = IntegerField('Posts', validators=[DataRequired(), NumberRange(min=0, max=1000000)])
    posts_per_day = DecimalField('Posts per Day', places=2, validators=[DataRequired(), NumberRange(min=0, max=1000)])
    verified = SelectField('Verified Account', choices=[('0','No'), ('1','Yes')], validators=[DataRequired()])
    submit = SubmitField('Analyze Account')
