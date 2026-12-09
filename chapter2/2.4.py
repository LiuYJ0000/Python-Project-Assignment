class Rectangle:
    def __init__(self,height,width):
        self.height = height
        self.width = width

    def area(self):
        return self.height * self.width

rectangle = Rectangle(3,5)
print("height : ",rectangle.height)
print("width : ",rectangle.width)
print("area : ",rectangle.area())