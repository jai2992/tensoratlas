Why does a 3×3 filter on a 5×5 input produce a 3×3 output at stride 1 and a 2×2 output at stride 2?

Try moving the window across the top row. With no padding, its left edge can start at columns 1, 2, and 3. Change the stride to 2 and it lands at columns 1 and 3. The same rule applies vertically, so nine output cells become four.

I built a 2D convolution simulator in Tensor Atlas so you can step through each window and see the products behind each output cell. Try switching back to stride 1 and adding one cell of zero padding. How many output positions do you get?

https://jai2992.github.io/tensoratlas/learn/convolution/
