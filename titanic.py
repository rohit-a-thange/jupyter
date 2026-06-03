import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
df = pd.read_csv(url)

# Understanding the data
print(df.info())
print(df.describe(),'\n')

print('Age count before filling missing values:', df['Age'].count(), '\n')
# We got Age count as 714, which means there are some missing values in the 'Age' column. We can fill those missing values with the mean of the 'Age' column.

# Handling the missing values in 'Age' column with the median of the column and Embarked column with the mode of the column
df['Age'] = df['Age'].fillna(df['Age'].median())
print('Age count after filling missing values:', df['Age'].count(), '\n')

df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])


# Remove duplicates
df.drop_duplicates()

# Filter data: Passengers in 1st class
first_class = df[df['Pclass'] == 1]
print('First Class Passengers:\n', first_class.head())

# Survival rate by class
survival_by_class = df.groupby('Pclass')['Survived'].mean()
survival_by_class.plot(kind='bar', color='skyblue', title='Survival Rate by Class', ylabel='Survival Rate', xlabel='Class')
plt.show()

# Histogram: Age distribution
sns.histplot(df['Age'], kde=True, bins=20, color='salmon')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()

# Scatter plot: Age vs Fare
plt.scatter(df['Age'], df['Fare'], alpha=0.5, color='green')
plt.title('Age vs Fare')
plt.xlabel('Age')
plt.ylabel('Fare')
plt.show()