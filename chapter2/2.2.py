def average(numbers):
    if not numbers:
        raise ValueError("numbers must not be empty")
    return sum(numbers) / len(numbers)

assert average([1, 2, 3, 4, 5]) == 3.0 #assert test
#exception handing test 
try: 
    average([])
except ValueError:
    print("empty input handled")

print(average([1,2,3,4,5]))