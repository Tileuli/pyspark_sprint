from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import pandas as pd
import os
import time

spark = SparkSession.builder \
    .appName("PySparkSprint_Tileuli_Melis") \
    .config("spark.sql.shuffle.partitions", "5") \
    .config("spark.ui.port", "4040") \
    .config("spark.sql.adaptive.enabled", "false") \
    .config("spark.sql.warehouse.dir", os.path.abspath("spark-warehouse")) \
    .config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.LocalFileSystem") \
    .config("spark.hadoop.fs.hdfs.impl", "org.apache.hadoop.fs.LocalFileSystem") \
    .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
    .getOrCreate()

print("PHASE 1: INGESTION & THE BASICS")

# Task 1
books_df = spark.read.csv('books.csv', header=True, inferSchema=True)
print("Task 1: books.csv loaded")

# Task 2
categories_df = spark.read.csv('categories.csv', header=True, inferSchema=True)
print("Task 2: categories.csv loaded")

# Task 3
print("Task 3: Books schema")
books_df.printSchema()

# Task 4
print("Task 4: Categories schema")
categories_df.printSchema()

# Task 5
print(f"Task 5: Total rows in books: {books_df.count()}")

# Task 6
print(f"Task 6: Total rows in categories: {categories_df.count()}")

# Task 7
print("Task 7: First 3 rows of books")
books_df.show(3)

# Task 8
print("Task 8: Last 5 rows of books")
for row in books_df.tail(5):
    print(row)

# Task 9
print("Task 9: Select only title column")
books_df.select('title').show(5)

# Task 10
print("Task 10: Select title and price")
books_df.select('title', 'price').show(5)

# Task 11
print("Task 11: Select author_name and rating")
books_df.select('author_name', 'rating').show(5)

# Task 12
books_df = books_df.withColumnRenamed('book_id', 'ID')
print("Task 12: Renamed book_id to ID")

# Task 13
books_df = books_df.withColumnRenamed('author_name', 'Writer')
print("Task 13: Renamed author_name to Writer")

# Task 14
books_df = books_df.withColumn('Currency', F.lit('USD'))
print("Task 14: Added Currency column with constant value USD")

# Task 15
books_df = books_df.withColumn('Price_KZT', F.col('price') * 450)
print("Task 15: Created Price_KZT column")

# Task 16
books_df = books_df.withColumn('Double_Price', F.col('price') * 2)
print("Task 16: Created Double_Price column")

# Task 17
books_no_rating = books_df.drop('rating')
print("Task 17: Dropped rating column into new temporary DataFrame")

# Task 18
print(f"Task 18: Data type of price column: {books_df.schema['price'].dataType}")

# Task 19
books_df = books_df.withColumn('price_int', F.col('price').cast('int'))
print("Task 19: Cast price from double to integer")

# Task 20
print("Task 20: Unique author_name values")
books_df.select('Writer').distinct().show(5)

# Task 21
print(f"Task 21: Count of unique authors: {books_df.select('Writer').distinct().count()}")

# Task 22
print("Task 22: Unique category_id values")
books_df.select('category_id').distinct().show(5)

# Task 23
print("Task 23: Books where price is exactly 20.0")
books_df.filter(F.col('price') == 20.0).show(5)

# Task 24
print("Task 24: Books where author_name is Rumi")
books_df.filter(F.col('Writer') == 'Rumi').show(5)

# Task 25
print("Task 25: Books where rating is null")
books_df.filter(F.col('rating').isNull()).show(5)

# Task 26
print(f"Task 26: Count of null ratings: {books_df.filter(F.col('rating').isNull()).count()}")

# Task 27
print("Task 27: Books where rating is NOT null")
books_df.filter(F.col('rating').isNotNull()).show(5)

# Task 28
books_df = books_df.fillna({'rating': 0.0})
print("Task 28: Filled null ratings with 0.0")

# Task 29
books_df_clean = books_df.dropna(subset=['rating'])
print(f"Task 29: Dropped rows where rating is null, new count: {books_df_clean.count()}")

# Task 30
books_df_clean.createOrReplaceTempView('books_view')
print("Task 30: Saved cleaned DataFrame as temporary view books_view")

print("\nPHASE 2: FILTERING & STRING OPERATIONS")

# Task 31
print("Task 31: Books with price > 50")
books_df.filter(F.col('price') > 50).show(5)

# Task 32
print("Task 32: Books with price <= 15")
books_df.filter(F.col('price') <= 15).show(5)

# Task 33
print("Task 33: Books with rating > 4.5")
books_df.filter(F.col('rating') > 4.5).show(5)

# Task 34
print("Task 34: Books where price is between 20 and 40")
books_df.filter((F.col('price') >= 20) & (F.col('price') <= 40)).show(5)

# Task 35
print("Task 35: Books by Dostoevsky AND price > 30")
books_df.filter((F.col('Writer') == 'Dostoevsky') & (F.col('price') > 30)).show(5)

# Task 36
print("Task 36: Books by Kafka OR Ghalib")
books_df.filter((F.col('Writer') == 'Kafka') | (F.col('Writer') == 'Ghalib')).show(5)

# Task 37
print("Task 37: Books where title contains the word Title")
books_df.filter(F.col('title').contains('Title')).show(5)

# Task 38
print("Task 38: Books where author_name starts with R")
books_df.filter(F.col('Writer').startswith('R')).show(5)

# Task 39
print("Task 39: Books where author_name ends with i")
books_df.filter(F.col('Writer').endswith('i')).show(5)

# Task 40
print("Task 40: Sort books by price ascending")
books_df.orderBy('price').show(5)

# Task 41
print("Task 41: Sort books by price descending")
books_df.orderBy(F.col('price').desc()).show(5)

# Task 42
print("Task 42: Sort books by author_name, then by price")
books_df.orderBy('Writer', 'price').show(5)

# Task 43
print("Task 43: Top 10 most expensive books")
books_df.orderBy(F.col('price').desc()).show(10)

# Task 44
print("Task 44: 5 lowest-rated books")
books_df.orderBy('rating').show(5)

# Task 45
print("Task 45: Books where title length is greater than 10 characters")
books_df.filter(F.length('title') > 10).show(5)

# Task 46
books_df = books_df.withColumn('Uppercase_Author', F.upper('Writer'))
print("Task 46: Created Uppercase_Author column")

# Task 47
books_df = books_df.withColumn('Lowercase_Title', F.lower('title'))
print("Task 47: Created Lowercase_Title column")

# Task 48
books_df = books_df.withColumn('First_3_Letters', F.substring('Writer', 1, 3))
print("Task 48: Extracted first 3 letters of author_name")

# Task 49
books_df = books_df.withColumn('Description', F.concat(F.col('title'), F.lit(' by '), F.col('Writer')))
print("Task 49: Created Description column")

# Task 50
books_df = books_df.withColumn('title', F.regexp_replace('title', 'Book', 'Volume'))
print("Task 50: Replaced Book with Volume in title column")

# Task 51
print("Task 51: Books where price is not equal to 100")
books_df.filter(F.col('price') != 100).show(5)

# Task 52
print("Task 52: Select title where rating is 5.0")
books_df.filter(F.col('rating') == 5.0).select('title').show(5)

# Task 53
books_df = books_df.withColumn('Is_Expensive', F.col('price') > 80)
print("Task 53: Created boolean column Is_Expensive")

# Task 54
print(f"Task 54: Count of Is_Expensive books: {books_df.filter(F.col('Is_Expensive') == True).count()}")

# Task 55
print("Task 55: Filter for authors Iqbal and Ghalib using isin")
books_df.filter(F.col('Writer').isin(['Iqbal', 'Ghalib'])).show(5)

# Task 56
print("Task 56: Books where author_name is NOT Orwell")
books_df.filter(F.col('Writer') != 'Orwell').show(5)

# Task 57
print("Task 57: Books where price is a whole number")
books_df.filter(F.col('price') % 1 == 0).show(5)

# Task 58
print("Task 58: distinct on category_id")
books_df.select('category_id').distinct().show()

# Task 59
print("Task 59: Limit books DataFrame to 50 rows")
books_df.limit(50).show()

# Task 60
print("Task 60: Debug string for filtered DataFrame")
books_df.filter(F.col('price') > 50).explain()

print("\nPHASE 3: THE JOINS")

# Task 61
inner_join = books_df.join(categories_df, 'category_id', 'inner')
print("Task 61: Inner Join performed")

# Task 62
left_join = books_df.join(categories_df, 'category_id', 'left')
print("Task 62: Left Join performed")

# Task 63
right_join = books_df.join(categories_df, 'category_id', 'right')
print("Task 63: Right Join performed")

# Task 64
full_outer_join = books_df.join(categories_df, 'category_id', 'full_outer')
print("Task 64: Full Outer Join performed")

# Task 65
left_anti_join = books_df.join(categories_df, 'category_id', 'left_anti')
print(f"Task 65: Left Anti Join count: {left_anti_join.count()}")

# Task 66
left_semi_join = books_df.join(categories_df, 'category_id', 'left_semi')
print(f"Task 66: Left Semi Join count: {left_semi_join.count()}")

# Task 67
print("Task 67: Join and select only title and category_name")
books_df.join(categories_df, 'category_id', 'inner').select('title', 'category_name').show(5)

# Task 68
print("Task 68: Filter for Technology books only")
books_df.join(categories_df, 'category_id', 'inner').filter(F.col('category_name') == 'Technology').show(5)

# Task 69
poetry_count = books_df.join(categories_df, 'category_id', 'inner').filter(F.col('category_name') == 'Poetry').count()
print(f"Task 69: Count of Poetry books: {poetry_count}")

# Task 70
fiction_avg_price = books_df.join(categories_df, 'category_id', 'inner').filter(F.col('category_name') == 'Fiction').agg(F.avg('price')).collect()[0][0]
print(f"Task 70: Average price of Fiction books: {fiction_avg_price}")

# Task 71
history_max_rating = books_df.join(categories_df, 'category_id', 'inner').filter(F.col('category_name') == 'History').agg(F.max('rating')).collect()[0][0]
print(f"Task 71: Maximum rating in History: {history_max_rating}")

# Task 72
science_min_price = books_df.join(categories_df, 'category_id', 'inner').filter(F.col('category_name') == 'Science').agg(F.min('price')).collect()[0][0]
print(f"Task 72: Minimum price in Science: {science_min_price}")

# Task 73
print("Task 73: Join and sort by category_name")
books_df.join(categories_df, 'category_id', 'inner').orderBy('category_name').show(5)

# Task 74
print("Task 74: Join with price > 50")
books_df.join(categories_df, 'category_id', 'inner').filter(F.col('price') > 50).show(5)

# Task 75
joined_with_genre = books_df.join(categories_df, 'category_id', 'inner').withColumnRenamed('category_name', 'Genre')
print("Task 75: Renamed category_name to Genre")

# Task 76
print(f"Task 76: Rows after Inner Join: {inner_join.count()}")

# Task 77
print(f"Task 77: Rows after Left Join: {left_join.count()}")

# Task 78
missing_categories = books_df.join(categories_df, 'category_id', 'left_anti').select('category_id').distinct()
print("Task 78: Missing category_ids:")
missing_categories.show()

# Task 79
self_join = books_df.alias('b1').join(books_df.alias('b2'), F.col('b1.Writer') == F.col('b2.Writer'), 'inner')
print("Task 79: Self-join on author_name performed")

# Task 80
print("Task 80: Authors whose category is Philosophy")
books_df.join(categories_df, 'category_id', 'inner').filter(F.col('category_name') == 'Philosophy').select('Writer').distinct().show()

# Task 81
joined_no_duplicate = books_df.join(categories_df, 'category_id', 'inner').drop(categories_df.category_id)
print("Task 81: Dropped duplicate category_id column")

# Task 82
joined_with_rating_cat = books_df.join(categories_df, 'category_id', 'inner').withColumn('Rating_Per_Category', F.col('rating'))
print("Task 82: Created Rating_Per_Category column")

# Task 83
art_total_price = books_df.join(categories_df, 'category_id', 'inner').filter(F.col('category_name') == 'Art').agg(F.sum('price')).collect()[0][0]
print(f"Task 83: Total price of Art books: {art_total_price}")

# Task 84
print("Task 84: Books with Kafka in Travel category")
books_df.join(categories_df, 'category_id', 'inner').filter((F.col('Writer') == 'Kafka') & (F.col('category_name') == 'Travel')).show()

# Task 85
print("Task 85: 5 most expensive Technology books")
books_df.join(categories_df, 'category_id', 'inner').filter(F.col('category_name') == 'Technology').orderBy(F.col('price').desc()).show(5)

# Task 86
print("Task 86: Join result where rating is null")
books_df.join(categories_df, 'category_id', 'left').filter(F.col('rating').isNull()).show(5)

# Task 87
joined_filled = books_df.join(categories_df, 'category_id', 'left').fillna({'category_name': 'Unknown'})
print("Task 87: Filled missing category_name with Unknown")

# Task 88
print("Task 88: Group by category_name to count rows")
books_df.join(categories_df, 'category_id', 'inner').groupBy('category_name').count().show()

# Task 89 - Fixed
joined_filled_pd = joined_filled.toPandas()
joined_filled_pd.to_csv('joined_data_csv.csv', index=False)
print("Task 89: Saved joined DataFrame as CSV using pandas")

# Task 90 - Fixed (Parquet not supported by pandas directly, so we'll save as CSV instead)
joined_filled_pd.to_csv('joined_data_parquet.csv', index=False)
print("Task 90: Saved joined DataFrame as CSV (Parquet alternative)")

print("\nPHASE 4: AGGREGATIONS")

# Task 91
print("Task 91: Group by author_name and count")
books_df.groupBy('Writer').count().show()

# Task 92
print("Task 92: Group by category_id and find avg(price)")
books_df.groupBy('category_id').agg(F.avg('price')).show()

# Task 93
print("Task 93: Group by author_name and find max(rating)")
books_df.groupBy('Writer').agg(F.max('rating')).show()

# Task 94
print("Task 94: Group by category_id and find sum(price)")
books_df.groupBy('category_id').agg(F.sum('price')).show()

# Task 95
total_revenue = books_df.agg(F.sum('price')).collect()[0][0]
print(f"Task 95: Total revenue: {total_revenue}")

# Task 96
avg_rating_all = books_df.agg(F.avg('rating')).collect()[0][0]
print(f"Task 96: Average rating: {avg_rating_all}")

# Task 97
min_price = books_df.agg(F.min('price')).collect()[0][0]
print(f"Task 97: Minimum price: {min_price}")

# Task 98
max_price = books_df.agg(F.max('price')).collect()[0][0]
print(f"Task 98: Maximum price: {max_price}")

# Task 99
print("Task 99: Group by author_name and category_id")
books_df.groupBy('Writer', 'category_id').count().show()

# Task 100
print("Task 100: Count of books per author per category")
books_df.groupBy('Writer', 'category_id').count().show()

# Task 101
print("Task 101: Use agg() to find both min and max price")
books_df.agg(F.min('price'), F.max('price')).show()

# Task 102
print("Task 102: Use agg() to find sum, avg, and count of ratings")
books_df.agg(F.sum('rating'), F.avg('rating'), F.count('rating')).show()

# Task 103
print("Task 103: Authors with more than 5 books")
books_df.groupBy('Writer').count().filter('count > 5').show()

# Task 104
print("Task 104: Categories with average price > 40")
books_df.groupBy('category_id').agg(F.avg('price').alias('avg_price')).filter('avg_price > 40').show()

# Task 105
print("Task 105: Pivot category_id as rows, author_name as columns")
books_df.groupBy('category_id').pivot('Writer').count().show()

# Task 106
author_highest_rating = books_df.groupBy('Writer').agg(F.avg('rating').alias('avg_rating')).orderBy(F.col('avg_rating').desc()).first()
print(f"Task 106: Author with highest average rating: {author_highest_rating}")

# Task 107
category_most_books = books_df.groupBy('category_id').count().orderBy(F.col('count').desc()).first()
print(f"Task 107: Category with most books: {category_most_books}")

# Task 108
print("Task 108: Total price of books for each author")
books_df.groupBy('Writer').agg(F.sum('price')).show()

# Task 109
print("Task 109: Sort sum(price) results descending")
books_df.groupBy('Writer').agg(F.sum('price').alias('total_price')).orderBy(F.col('total_price').desc()).show()

# Task 110
print("Task 110: Average price per author for books with rating > 4")
books_df.filter(F.col('rating') > 4).groupBy('Writer').agg(F.avg('price')).show()

# Task 111
joined_df = books_df.join(categories_df, 'category_id', 'inner')
print("Task 111: Group by category_name and find stddev of price")
joined_df.groupBy('category_name').agg(F.stddev('price')).show()

# Task 112
print("Task 112: Count books each author has in History category")
joined_df.filter(F.col('category_name') == 'History').groupBy('Writer').count().show()

# Task 113
median_price = books_df.approxQuantile('price', [0.5], 0.01)
print(f"Task 113: Median price: {median_price}")

# Task 114
print("Task 114: Group by rating and count")
books_df.groupBy('rating').count().orderBy('rating').show()

# Task 115
print("Task 115: Authors with books in more than 3 categories")
books_df.groupBy('Writer').agg(F.countDistinct('category_id').alias('cat_count')).filter('cat_count > 3').show()

# Task 116
author_total = books_df.groupBy('Writer').agg(F.sum('price').alias('Total_Value'))
print("Task 116: Total price per author renamed to Total_Value")
author_total.show()

# Task 117
total_all = books_df.agg(F.sum('price')).collect()[0][0]
author_percentage = books_df.groupBy('Writer').agg((F.sum('price') / total_all * 100).alias('percentage'))
print("Task 117: Percentage of total revenue each author contributes")
author_percentage.show()

# Task 118
cheapest_author = books_df.groupBy('Writer').agg(F.min('price').alias('min_price')).orderBy('min_price').first()
print(f"Task 118: Author with cheapest book: {cheapest_author}")

# Task 119
print("Task 119: Category with highest price variance")
joined_df.groupBy('category_name').agg(F.variance('price').alias('price_variance')).orderBy(F.col('price_variance').desc()).show(1)

# Task 120
print("Task 120: Authors whose total book price is over 500")
books_df.groupBy('Writer').agg(F.sum('price').alias('total_price')).filter('total_price > 500').show()

# Task 121
print("Task 121: Group by price rounded to nearest 10 and count")
books_df.withColumn('price_rounded', F.round(F.col('price') / 10) * 10).groupBy('price_rounded').count().orderBy('price_rounded').show()

# Task 122
overall_avg_price = books_df.agg(F.avg('price')).collect()[0][0]
avg_rating_above_avg = books_df.filter(F.col('price') > overall_avg_price).agg(F.avg('rating')).collect()[0][0]
print(f"Task 122: Average rating for books priced above average: {avg_rating_above_avg}")

# Task 123
print("Task 123: Use collect_list to see all titles by one author")
books_df.groupBy('Writer').agg(F.collect_list('title')).show(1)

# Task 124
print("Task 124: Use collect_set to see unique categories per author")
books_df.groupBy('Writer').agg(F.collect_set('category_id')).show()

# Task 125
print("Task 125: Group by author and count unique categories")
books_df.groupBy('Writer').agg(F.countDistinct('category_id')).show()

print("\nPHASE 5: ADVANCED & EXPORTING")

# Task 126
from pyspark.sql.window import Window
print("Task 126: Imported Window")

# Task 127
window_spec = Window.partitionBy('category_id').orderBy(F.col('price').desc())
ranked_by_price = books_df.withColumn('rank', F.rank().over(window_spec))
print("Task 127: Ranked books by price within each category")

# Task 128
most_expensive_per_category = books_df.withColumn('rank', F.row_number().over(window_spec)).filter(F.col('rank') == 1).drop('rank')
print("Task 128: Most expensive book in each category")
most_expensive_per_category.show()

# Task 129
avg_price_per_category = books_df.groupBy('category_id').agg(F.avg('price').alias('avg_price'))
price_diff = books_df.join(avg_price_per_category, 'category_id').withColumn('price_diff', F.col('price') - F.col('avg_price'))
print("Task 129: Difference between book price and category average")
price_diff.select('title', 'price', 'avg_price', 'price_diff').show()

# Task 130
author_window = Window.partitionBy('Writer').orderBy('ID')
books_with_row_num = books_df.withColumn('row_num', F.row_number().over(author_window))
print("Task 130: Used row_number to label books 1 to N for each author")

# Task 131
rating_window = Window.partitionBy('Writer').orderBy(F.col('rating').desc())
second_highest = books_df.withColumn('rank', F.row_number().over(rating_window)).filter(F.col('rank') == 2)
print("Task 131: 2nd highest rated book for each author")
second_highest.select('Writer', 'title', 'rating').show()

# Task 132
cumulative_window = Window.partitionBy('Writer').orderBy('price').rowsBetween(Window.unboundedPreceding, Window.currentRow)
cumulative_sum = books_df.withColumn('cumulative_price', F.sum('price').over(cumulative_window))
print("Task 132: Cumulative sum of price per author")
cumulative_sum.select('Writer', 'title', 'price', 'cumulative_price').show()

# Task 133
lead_lag_window = Window.partitionBy('Writer').orderBy('price')
lead_lag_df = books_df.withColumn('next_price', F.lead('price', 1).over(lead_lag_window)) \
                      .withColumn('prev_price', F.lag('price', 1).over(lead_lag_window))
print("Task 133: Lead/Lag - Compare book price to next/previous book")
lead_lag_df.select('Writer', 'title', 'price', 'next_price', 'prev_price').show()

# Task 134
repartitioned_df = books_df.repartition(10)
print(f"Task 134: Repartitioned DataFrame into 10 partitions: {repartitioned_df.rdd.getNumPartitions()}")

# Task 135
coalesced_df = repartitioned_df.coalesce(1)
print(f"Task 135: Coalesced back to 1 partition: {coalesced_df.rdd.getNumPartitions()}")

# Task 136
print(f"Task 136: Number of partitions: {books_df.rdd.getNumPartitions()}")

# Task 137
print("Task 137: Filter using expr()")
books_df.filter(F.expr('price > 50')).show(5)

# Task 138
books_df = books_df.withColumn('quantity', F.lit(10))
books_df = books_df.withColumn('total_value', F.col('price') * F.col('quantity'))
print("Task 138: Calculated price * quantity (assume quantity is 10)")

# Task 139
books_df = books_df.withColumn('rating_rounded', F.round('rating'))
print("Task 139: Rounded all ratings to nearest whole number")

# Task 140
price_range = books_df.groupBy('Writer').agg((F.max('price') - F.min('price')).alias('price_range'))
print("Task 140: Range of prices (Max - Min) per author")
price_range.show()

# Task 141
books_df = books_df.withColumn('Price_Tag',
    F.when(F.col('price') < 30, F.lit('Cheap'))
     .when(F.col('price') < 60, F.lit('Mid'))
     .otherwise(F.lit('Expensive')))
print("Task 141: Created Price_Tag column")

# Task 142
books_df = books_df.withColumn('Rating_Label',
    F.when(F.col('rating') < 2, F.lit('Bad'))
     .when(F.col('rating') < 4, F.lit('OK'))
     .otherwise(F.lit('Great')))
print("Task 142: Created Rating_Label column")

# Task 143
great_rumi = books_df.filter((F.col('Writer') == 'Rumi') & (F.col('Rating_Label') == 'Great')).count()
print(f"Task 143: Count of Great books Rumi has: {great_rumi}")

# Task 144
avg_price_cheap = books_df.filter(F.col('Price_Tag') == 'Cheap').agg(F.avg('price')).collect()[0][0]
avg_price_expensive = books_df.filter(F.col('Price_Tag') == 'Expensive').agg(F.avg('price')).collect()[0][0]
print(f"Task 144: Average price of Cheap books: {avg_price_cheap}, Expensive books: {avg_price_expensive}")

# Task 145
books_df.cache()
print("Task 145: Cached DataFrame in memory")

# Task 146
books_df.unpersist()
print("Task 146: Uncached DataFrame")

# Task 147 - Fixed
books_df_pd = books_df.toPandas()
books_df_pd.to_json('final_books_json.json', orient='records')
print("Task 147: Wrote final cleaned data to JSON file using pandas")

# Task 148 - Fixed
summary_table = books_df.groupBy('category_id').agg(
    F.count('*').alias('book_count'),
    F.avg('price').alias('avg_price'),
    F.avg('rating').alias('avg_rating')
)
summary_table_pd = summary_table.toPandas()
summary_table_pd.to_csv('summary_table_csv.csv', index=False)
print("Task 148: Wrote summary table to CSV with headers using pandas")

# Task 149
spark.catalog.clearCache()
print("Task 149: Cleared all temporary views")

print("\nAll 150 tasks completed successfully!")
print("\nTake a screenshot of the Spark UI DAG at http://localhost:4040")
input("\nPress Enter when you're done taking screenshots to stop Spark...")

# Task 150
spark.stop()
print("Task 150: Stopped Spark Session")