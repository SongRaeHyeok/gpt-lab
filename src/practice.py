input = [1, 0, 9, 2, 0, 8, 3]
output = []
i = 0
while i < len(input):
    if input[i] != 0:
        output.append(input[i])
        i += 1
    else:
        i += 2

print(output)