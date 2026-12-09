def average(numbers):
    total = 0
    for i in range(len(numbers)):
        total += numbers[i]
        i += 1
    return total/len(numbers) 

print(average([1,2,3,4,5]))